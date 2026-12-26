"""Strict JSONL loading for documents and queries."""

import json
from dataclasses import dataclass


class DataError(ValueError):
    pass


@dataclass(frozen=True)
class Doc:
    id: str
    text: str
    triplets: tuple = ()


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    relevant: frozenset


def _records(path):
    try:
        with open(path, encoding="utf-8-sig") as fh:
            for number, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                where = f"{path}:{number}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DataError(f"{where}: invalid JSON ({exc.msg})") from None
                if not isinstance(record, dict):
                    raise DataError(f"{where}: each line must be a JSON object")
                yield where, record
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(f"cannot read {path}: {exc}") from None


def _string(record, key, where):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"{where}: '{key}' must be a non-empty string")
    return value


def _triplet(raw, where):
    if isinstance(raw, dict):
        raw = [raw.get("subject"), raw.get("relation"), raw.get("object")]
    if not (isinstance(raw, list) and len(raw) == 3
            and all(isinstance(p, str) and p.strip() for p in raw)):
        raise DataError(f"{where}: each triplet must be [subject, relation, object] "
                        "or an object with those keys, all non-empty strings")
    return tuple(raw)


def load_docs(path):
    docs, seen = [], set()
    for where, record in _records(path):
        doc_id = _string(record, "id", where)
        if doc_id in seen:
            raise DataError(f"{where}: duplicate document id '{doc_id}'")
        seen.add(doc_id)
        triplets = record.get("triplets", [])
        if not isinstance(triplets, list):
            raise DataError(f"{where}: 'triplets' must be a list")
        docs.append(Doc(doc_id, _string(record, "text", where),
                        tuple(_triplet(t, where) for t in triplets)))
    if not docs:
        raise DataError(f"{path}: no documents")
    return docs


def load_queries(path, docs):
    known = {d.id for d in docs}
    queries, seen = [], set()
    for where, record in _records(path):
        query_id = _string(record, "id", where)
        if query_id in seen:
            raise DataError(f"{where}: duplicate query id '{query_id}'")
        seen.add(query_id)
        relevant = record.get("relevant")
        if not (isinstance(relevant, list) and relevant
                and all(isinstance(r, str) for r in relevant)):
            raise DataError(f"{where}: 'relevant' must be a non-empty list of document ids")
        unknown = sorted(set(relevant) - known)
        if unknown:
            raise DataError(f"{where}: unknown relevant document id(s): {', '.join(unknown)}")
        queries.append(Query(query_id, _string(record, "text", where), frozenset(relevant)))
    if not queries:
        raise DataError(f"{path}: no queries")
    return queries
