"""
Cached, rate-limited Wikidata client.

Query logic mirrors ImprovedWikidataLinker in preprocess/graph_pipeline_indo.py
(same SPARQL text, same API fallback, same dedup-by-property), with three changes
needed to run 56k articles and to support the error analysis:

  1. Every response is cached in SQLite and shared across articles (entities such
     as "Indonesia" are fetched once instead of thousands of times).
  2. HTTP 429/5xx/timeouts are retried with exponential backoff. The original code
     silently returned [] on any non-200 status, which turned rate-limit errors
     into "entity has no relationships" - an unmeasured noise source.
  3. Requests that still fail after retries are recorded (not cached) so the
     error analysis can separate "not in Wikidata" from "request failed".
"""

import json
import sqlite3
import threading
import time

import requests

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
API_URL = "https://www.wikidata.org/w/api.php"


class WikidataClient:
    def __init__(self, cache_path, user_agent, sparql_concurrency=4, api_concurrency=4,
                 max_retries=6, offline=False):
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS failures (key TEXT, error TEXT, ts REAL)")
        self.db.commit()
        self.db_lock = threading.Lock()
        self.sparql_sem = threading.Semaphore(sparql_concurrency)
        self.api_sem = threading.Semaphore(api_concurrency)
        self.max_retries = max_retries
        self.offline = offline  # cache-only mode (used when assembling graphs)
        self.local = threading.local()
        self.headers = {"User-Agent": user_agent, "Accept": "application/json"}
        self.stats = {"hit": 0, "miss": 0, "fail": 0}

    # ------------------------------------------------------------------ cache
    def _get(self, key):
        with self.db_lock:
            row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def _put(self, key, value):
        with self.db_lock:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, json.dumps(value)))
            self.db.commit()

    def _fail(self, key, error):
        self.stats["fail"] += 1
        with self.db_lock:
            self.db.execute("INSERT INTO failures VALUES (?, ?, ?)", (key, str(error)[:500], time.time()))
            self.db.commit()

    def _session(self):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers.update(self.headers)
        return self.local.s

    def _request(self, url, params, sem, timeout):
        """GET with retries. Returns parsed JSON or raises after max_retries."""
        last_err = None
        for attempt in range(self.max_retries):
            with sem:
                try:
                    r = self._session().get(url, params=params, timeout=timeout)
                except requests.RequestException as e:
                    last_err = e
                    r = None
            if r is not None and r.status_code == 200:
                return r.json()
            if r is not None:
                last_err = f"HTTP {r.status_code}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break  # e.g. 400 malformed query: retrying will not help
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt
            else:
                wait = 2 ** attempt
            time.sleep(min(wait, 60))
        raise RuntimeError(last_err)

    def cached(self, key, fetch):
        value = self._get(key)
        if value is not None:
            self.stats["hit"] += 1
            return value, True
        if self.offline:
            return None, False
        self.stats["miss"] += 1
        try:
            value = fetch()
        except Exception as e:  # noqa: BLE001
            self._fail(key, e)
            return None, False
        self._put(key, value)
        return value, True

    # ------------------------------------------------------------ entity search
    def search(self, name, language="en", limit=3):
        """wbsearchentities, as in ImprovedWikidataLinker.search_wikidata_entity.
        Returns (results, ok); ok=False means the request failed (not 'no match')."""
        params = {"action": "wbsearchentities", "search": name, "language": language,
                  "format": "json", "limit": limit}
        value, ok = self.cached(
            f"search|{language}|{limit}|{name}",
            lambda: [{"id": r["id"], "label": r.get("label", ""), "description": r.get("description", "")}
                     for r in self._request(API_URL, params, self.api_sem, 10).get("search", [])],
        )
        return (value or []), ok

    # ------------------------------------------------------------ relationships
    def _sparql_relationships(self, entity_id, max_relationships):
        query = f"""
        SELECT DISTINCT ?property ?propertyLabel ?value ?valueLabel WHERE {{
          {{
            wd:{entity_id} ?property ?value .
            ?prop wikibase:directClaim ?property .
            FILTER(?property != wdt:P31)  # Exclude instance of for now
          }}
          UNION
          {{
            ?value ?property wd:{entity_id} .
            ?prop wikibase:directClaim ?property .
            FILTER(?property != wdt:P31)  # Exclude instance of for now
          }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,id" . }}
        }}
        LIMIT {max_relationships}
        """

        def fetch():
            data = self._request(SPARQL_ENDPOINT, {"query": query, "format": "json"}, self.sparql_sem, 30)
            return [{
                "property": b.get("property", {}).get("value", ""),
                "property_label": b.get("propertyLabel", {}).get("value", ""),
                "value": b.get("value", {}).get("value", ""),
                "value_label": b.get("valueLabel", {}).get("value", ""),
                "relationship_type": "sparql",
            } for b in data.get("results", {}).get("bindings", [])]

        return self.cached(f"sparql|{entity_id}|{max_relationships}", fetch)

    def property_label(self, prop_id):
        value, _ = self.cached(
            f"plabel|{prop_id}",
            lambda: self._request(API_URL, {"action": "wbgetentities", "ids": prop_id, "format": "json",
                                            "languages": "en", "props": "labels"}, self.api_sem, 10)
            .get("entities", {}).get(prop_id, {}).get("labels", {}).get("en", {}).get("value", prop_id),
        )
        return value or prop_id

    def _api_relationships(self, entity_id, max_relationships):
        def fetch():
            data = self._request(API_URL, {"action": "wbgetentities", "ids": entity_id, "format": "json",
                                           "languages": "en|id", "props": "claims"}, self.api_sem, 15)
            return data.get("entities", {}).get(entity_id, {}).get("claims", {})

        claims, ok = self.cached(f"claims|{entity_id}", fetch)
        if not ok:
            return [], False
        relationships, count = [], 0
        for prop_id, claim_list in claims.items():
            if count >= max_relationships:
                break
            prop_label = self.property_label(prop_id)
            for claim in claim_list[:3]:
                if count >= max_relationships:
                    break
                snak = claim.get("mainsnak", {})
                if snak.get("snaktype") != "value":
                    continue
                dv = snak.get("datavalue", {})
                vtype = dv.get("type", "")
                prop_uri = f"http://www.wikidata.org/prop/direct/{prop_id}"
                if vtype == "wikibase-entityid":
                    vid = dv.get("value", {}).get("id", "")
                    if vid:
                        relationships.append({"property": prop_uri, "property_label": prop_label,
                                              "value": f"http://www.wikidata.org/entity/{vid}",
                                              "value_label": vid, "relationship_type": "api"})
                        count += 1
                elif vtype in ("string", "monolingualtext"):
                    v = dv.get("value", "")
                    if isinstance(v, dict):
                        v = v.get("text", str(v))
                    relationships.append({"property": prop_uri, "property_label": prop_label,
                                          "value": str(v), "value_label": str(v), "relationship_type": "api"})
                    count += 1
                elif vtype == "time":
                    t = dv.get("value", {}).get("time", "")
                    if t:
                        relationships.append({"property": prop_uri, "property_label": prop_label,
                                              "value": t, "value_label": t, "relationship_type": "api"})
                        count += 1
        return relationships, True

    def get_enhanced_relationships(self, entity_id, max_relationships=50):
        """Same composition as the original: SPARQL, API fallback if < 5, dedup by property.
        Returns (relationships, ok) where ok=False if any underlying request failed."""
        sparql, ok1 = self._sparql_relationships(entity_id, max_relationships)
        relationships = list(sparql or [])
        ok2 = True
        if len(relationships) < 5:
            api, ok2 = self._api_relationships(entity_id, max_relationships)
            relationships.extend(api)
        seen, unique = set(), []
        for rel in relationships:
            key = rel.get("property", "")
            if key not in seen:
                seen.add(key)
                unique.append(rel)
        return unique[:max_relationships], (ok1 and ok2)

    def basic_relationships(self, entity_id):
        query = f"""
        SELECT ?value ?valueLabel WHERE {{
          wd:{entity_id} wdt:P31 ?value .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
        }}
        LIMIT 5
        """

        def fetch():
            data = self._request(SPARQL_ENDPOINT, {"query": query, "format": "json"}, self.sparql_sem, 20)
            return [{"property": "http://www.wikidata.org/prop/direct/P31", "property_label": "instance of",
                     "value": b.get("value", {}).get("value", ""),
                     "value_label": b.get("valueLabel", {}).get("value", ""),
                     "relationship_type": "basic_fallback"}
                    for b in data.get("results", {}).get("bindings", [])]

        value, _ = self.cached(f"basic|{entity_id}", fetch)
        return value or []

    # ----------------------------------------------- metadata for error analysis
    def entity_info(self, qids):
        """Labels (en/id/ms), descriptions, aliases and P31 for a list of QIDs (batched by 50)."""
        out, todo = {}, []
        for q in qids:
            v = self._get(f"info|{q}")
            if v is not None:
                out[q] = v
            else:
                todo.append(q)
        if self.offline:
            return out
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            try:
                data = self._request(API_URL, {"action": "wbgetentities", "ids": "|".join(chunk), "format": "json",
                                               "languages": "en|id|ms", "props": "labels|descriptions|aliases|claims"},
                                     self.api_sem, 30)
            except Exception as e:  # noqa: BLE001
                for q in chunk:
                    self._fail(f"info|{q}", e)
                continue
            for q in chunk:
                ent = data.get("entities", {}).get(q, {})
                claims = ent.get("claims", {})
                p31 = [c["mainsnak"]["datavalue"]["value"]["id"] for c in claims.get("P31", [])
                       if c.get("mainsnak", {}).get("snaktype") == "value"]
                info = {
                    "labels": {k: v["value"] for k, v in ent.get("labels", {}).items()},
                    "descriptions": {k: v["value"] for k, v in ent.get("descriptions", {}).items()},
                    "aliases": {k: [a["value"] for a in v] for k, v in ent.get("aliases", {}).items()},
                    "p31": p31,
                    "n_claims": sum(len(v) for v in claims.values()),
                    "missing": "missing" in ent,
                }
                self._put(f"info|{q}", info)
                out[q] = info
        return out

    def property_datatypes(self, prop_ids):
        """Datatype of each property (e.g. 'external-id', 'wikibase-item'), batched by 50."""
        out, todo = {}, []
        for p in prop_ids:
            v = self._get(f"ptype|{p}")
            if v is not None:
                out[p] = v
            else:
                todo.append(p)
        if self.offline:
            return out
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            try:
                data = self._request(API_URL, {"action": "wbgetentities", "ids": "|".join(chunk), "format": "json",
                                               "props": "datatype|labels", "languages": "en"}, self.api_sem, 30)
            except Exception as e:  # noqa: BLE001
                for p in chunk:
                    self._fail(f"ptype|{p}", e)
                continue
            for p in chunk:
                ent = data.get("entities", {}).get(p, {})
                v = {"datatype": ent.get("datatype", "unknown"),
                     "label": ent.get("labels", {}).get("en", {}).get("value", p)}
                self._put(f"ptype|{p}", v)
                out[p] = v
        return out

    def subclass_of_any(self, class_qid, targets):
        """Which of `targets` the class is a (transitive) subclass of. Used for NER-type consistency."""
        values = " ".join(f"wd:{t}" for t in targets)
        query = f"SELECT DISTINCT ?t WHERE {{ VALUES ?t {{ {values} }} wd:{class_qid} wdt:P279* ?t . }}"

        def fetch():
            data = self._request(SPARQL_ENDPOINT, {"query": query, "format": "json"}, self.sparql_sem, 30)
            return [b["t"]["value"].split("/")[-1] for b in data.get("results", {}).get("bindings", [])]

        value, ok = self.cached(f"subcls|{class_qid}|{','.join(targets)}", fetch)
        return (value or []), ok
