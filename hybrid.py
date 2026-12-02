"""Local BM25 and dense retrieval over shared SQLite passage IDs."""
from collections import defaultdict
import re

import numpy as np


def ensure_keyword_index(db):
    # Backfill and install triggers in the same transaction, even on concurrent startup.
    db.execute("begin immediate")
    if db.execute("select 1 from sqlite_master where name='passage_fts'").fetchone():
        return
    db.execute("create virtual table passage_fts using fts5(filename, title, loc, passage)")
    fields = "insert into passage_fts(rowid,filename,title,loc,passage)"
    db.execute(f"{fields} select c.rowid,b.filename,b.title,c.loc,c.passage from chunks c join books b on b.id=c.book")
    insert_new = f"{fields} select new.rowid,filename,title,new.loc,new.passage from books where id=new.book;"
    db.execute(f"create trigger fts_insert after insert on chunks begin {insert_new} end")
    db.execute("create trigger fts_delete after delete on chunks begin delete from passage_fts where rowid=old.rowid; end")
    db.execute(f"create trigger fts_update after update of passage,loc,book on chunks begin "
               f"delete from passage_fts where rowid=old.rowid; {insert_new} end")


STOP = set("a an and are as at be by can did do does find for from give i in is it me of on or should that the their this to what which who with would".split())


def lexical_hits(db, question, scope):
    words = [w for w in dict.fromkeys(re.findall(r"[^\W_]+", question.casefold())) if w not in STOP]
    if not words:
        return []
    # User text is literal. SQL parameters and quoted terms keep FTS syntax out of the query.
    phrases = re.findall(r"\b[^\W_]+(?:[-_/][^\W_]+)+\b", question.casefold())
    match = " OR ".join(f'"{w}"' for w in [*phrases[:12], *words[:64]])
    sql = ("select c.rowid,c.book from passage_fts join chunks c on c.rowid=passage_fts.rowid "
           "where passage_fts match ?")
    if scope:
        sql += " and c.book in (" + ",".join("?" for _ in scope) + ")"
    return db.execute(sql + " order by bm25(passage_fts,4,3,1,1),c.rowid limit 60", [match,*scope]).fetchall()


def hybrid_candidates(db, question, query, scope):
    doc_scores = {}
    for book, blob in db.execute("select book, vector from nandi_document_vectors"):
        score = float(query @ np.frombuffer(blob, dtype="float32"))
        doc_scores[book] = max(doc_scores.get(book, -1), score)
    lexical = lexical_hits(db, question, scope)
    books = set(scope or sorted(doc_scores, key=doc_scores.get, reverse=True)[:20])
    books.update(book for _, book in lexical)
    if not books:
        return []
    rows = db.execute("select c.rowid as seq,c.book,b.title,b.filename,c.loc,c.passage,c.vector "
                      "from chunks c join books b on b.id=c.book where c.book in ("
                      + ",".join("?" for _ in books) + ") order by c.rowid", tuple(books))
    passages, dense = {}, []
    for row in rows:
        seq = row["seq"]
        passages[seq] = row
        score = (doc_scores[row["book"]] + float(query @ np.frombuffer(row["vector"], dtype="float32"))) / 2
        if scope or score >= 0.22:
            dense.append((score,seq))
    dense.sort(key=lambda pair: -pair[0])
    # Reciprocal rank fusion avoids comparing raw BM25 scores to cosine similarities.
    fused = defaultdict(float)
    # Literal identifiers favor lexical matches; general questions favor semantic similarity.
    identifier = bool(re.search(r"\w+[-_/]\w*\d", question))
    lexical_weight = 1.5 if identifier else 0.7
    for weight, ranking in ((1.0, [seq for _,seq in dense[:60]]),
                            (lexical_weight, [seq for seq,_ in lexical])):
        for rank, seq in enumerate(ranking, 1):
            fused[seq] += weight / (10 + rank)
    order = sorted(fused, key=fused.get, reverse=True)
    # Reserve room in the shortlist for each search method's strongest evidence.
    leaders = [seq for _, seq in dense[:2]] + [seq for seq, _ in lexical[:1]]
    shortlist = list(dict.fromkeys(leaders + order))[:5]
    shortlist.sort(key=fused.get, reverse=True)
    preferred = set(shortlist)
    return [passages[seq] for seq in shortlist + [seq for seq in order if seq not in preferred]]
