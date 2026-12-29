"""Log-likelihood of every hypothesis under a causal LLM, as in llm_score.py, but beginnings that several hypotheses of a list share are calculated once.

The hypotheses of an utterance form a tree of tokens. All nodes of a tree go through the model together; a node sees only the nodes on its own path
(attention mask) and has its depth as position, so its output is the same as in the separate hypothesis. With our lists, this needs 39 instead of 100
million steps. The attention is calculated here in 32-bit precision, with the limit that Gemma 2 applies to its attention scores; the rest of the model
runs in bfloat16, as in llm_score.py.

The utterances are divided into pieces. A job takes the next piece that nobody has started, so any number of jobs can work on one model at the same
time, and a job that is stopped loses only its last piece. When nothing is left to do for its model, a job goes on with the first unfinished model in
work/trie_queue.txt (one per line, written like the arguments of this program).

Test with 60 utterances (work/trie_test): the scores differ from those of the same model in 32-bit precision by 0.005 on average (standard deviation
0.25) for GaMS-2B and by 0.035 (0.16) for GaMS-1B, whose scores from llm_score.py differ by 0.044 (0.17).

Usage: trie_score.py <llm> <tokenizer> <lists> <name> [--limit N] [--check scores.npy]        pieces in scores/trie/<lists>/<name>/
       trie_score.py --join <lists> <name>                                                    -> scores/<name>.npy (test sets) and scores/<name>.dev.npy (development set), or scores/<lists>/ if <lists> is not "plain" """
import argparse
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PAPER = Path(__file__).resolve().parents[1]
PIECES, N = 60, 100


def pieces(lists):
    f = pd.read_parquet(PAPER / f"lists/{lists}_clean.parquet", columns=["set", "utt", "rank", "text_id"], filters=[("rank", "<", N)]).sort_values(["set", "utt", "rank"], kind="stable")
    start = np.flatnonzero(np.r_[True, (f["set"].to_numpy()[1:] != f["set"].to_numpy()[:-1]) | (f.utt.to_numpy()[1:] != f.utt.to_numpy()[:-1])])
    ids, end = f.text_id.to_numpy(), np.r_[start[1:], len(f)]
    # neighbouring pieces mix the test sets, so that all pieces take about the same time
    return [[ids[a:b] for a, b in zip(start[k::PIECES], end[k::PIECES])] for k in range(PIECES)]


def development(lists):
    """For every piece the text ids and a mask of those that stand in lists of the development set."""
    f = pd.read_parquet(PAPER / f"lists/{lists}_clean.parquet", columns=["set", "utt", "rank", "text_id"], filters=[("rank", "<", N)]).sort_values(["set", "utt", "rank"], kind="stable")
    s, u = f["set"].to_numpy(), f.utt.to_numpy()
    piece = (np.cumsum(np.r_[True, (s[1:] != s[:-1]) | (u[1:] != u[:-1])]) - 1) % PIECES
    ids, dev = f.text_id.to_numpy(), s == "ARTUR-dev"
    return [(ids[piece == k], dev[piece == k]) for k in range(PIECES)]


def tree(sequences):
    """token, parent, depth of every node; for every sequence the nodes of its path. The first token of all sequences is the root."""
    order = sorted(range(len(sequences)), key=sequences.__getitem__)
    token, parent, depth, paths, last, path = [], [], [], [None] * len(sequences), (), []
    for i in order:
        s, k = sequences[i], 0
        for a, b in zip(s, last):
            if a != b:
                break
            k += 1
        path = path[:k]
        for d in range(k, len(s)):
            token.append(s[d])
            parent.append(path[-1] if path else -1)
            depth.append(d)
            path.append(len(token) - 1)
        paths[i], last = np.array(path), s
    return np.array(token), np.array(parent), np.array(depth), paths


def ancestors(parent, depth):
    a = np.zeros((len(parent), len(parent)), bool)
    np.fill_diagonal(a, True)
    for d in range(1, depth.max() + 1):
        at = np.flatnonzero(depth == d)
        a[at] |= a[parent[at]]
    return a


def attention(module, query, key, value, mask, scaling=None, softcap=None, **_):
    """Attention in 32 bits; the 16-bit scores of the library's own version would be rounded too coarsely."""
    import torch

    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        key, value = (x.repeat_interleave(groups, 1) for x in (key, value))
    weights = torch.matmul(query.float(), key.float().transpose(2, 3)) * (scaling if scaling is not None else query.shape[-1] ** -0.5)
    if softcap is not None:
        weights = torch.tanh(weights / softcap) * softcap
    weights = torch.softmax(weights.masked_fill(~mask, float("-inf")), -1)
    return torch.matmul(weights, value.float()).to(query.dtype).transpose(1, 2).contiguous(), None


def main(a):
    import torch
    from transformers import AttentionInterface, AutoModelForCausalLM

    AttentionInterface.register("tree", attention)

    sys.path.insert(0, "/home_ro/slollmasr")
    from llm_score import encode
    from rescoring.causal.custom_tokenizer import CustomTokenizer

    folder = PAPER / f"scores/trie/{a.lists}/{a.name}"
    folder.mkdir(parents=True, exist_ok=True)
    work, texts = pieces(a.lists), pq.read_table(PAPER / "work/texts.parquet", columns=["text"])["text"]
    tokenizer = CustomTokenizer(a.tokenizer)
    assert tokenizer.bos_id is not None and tokenizer.eos_id is not None
    gemma = "gemma" in a.llm.lower() or "gams-2b" in a.llm.lower() or "gams-9b" in a.llm.lower() or "gams-27b" in a.llm.lower() or "gams3" in a.llm.lower()
    model = AutoModelForCausalLM.from_pretrained(a.llm, is_decoder=True, attn_implementation="eager", dtype=getattr(torch, a.dtype), device_map={"": 0}).eval()
    decoder, head, config = model.get_decoder(), model.get_output_embeddings(), model.config.get_text_config()
    cap, heads = getattr(config, "final_logit_softcapping", None), config.num_attention_heads
    if not a.eager:
        decoder.config._attn_implementation = config._attn_implementation = "tree"
    print(f"{a.llm}: {type(decoder).__name__}, attention {config._attn_implementation}, limit of the attention scores {getattr(config, 'attn_logit_softcapping', None)}, logit cap {cap}, {torch.cuda.get_device_name()}, "
          f"{torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    @torch.inference_mode()
    def forward(batch):
        """Log-probabilities for the queries (node, next token) of several trees."""
        width = max(len(t[0]) for t in batch)
        tokens, position = np.zeros((len(batch), width), np.int64), np.zeros((len(batch), width), np.int64)
        see = np.zeros((len(batch), width, width), bool)
        see[:, np.arange(width), np.arange(width)] = True
        for i, (token, parent, depth, _) in enumerate(batch):
            n = len(token)
            tokens[i, :n], position[i, :n], see[i, :n, :n] = token, depth, ancestors(parent, depth)
        see = torch.from_numpy(see).cuda()[:, None]
        mask = torch.zeros(see.shape, dtype=model.dtype, device="cuda").masked_fill_(~see, torch.finfo(model.dtype).min) if a.eager else see
        mask = {"full_attention": mask, "sliding_attention": mask} if gemma else mask
        hidden = decoder(input_ids=torch.from_numpy(tokens).cuda(), attention_mask=mask, position_ids=torch.from_numpy(position).cuda(), use_cache=False).last_hidden_state
        rows, columns, nexts = [], [], []
        for i, (token, parent, _, paths) in enumerate(batch):
            ends = np.array([p[-1] for p in paths])
            rows.append(np.full(len(token) - 1 + len(ends), i))
            columns.append(np.r_[parent[1:], ends])
            nexts.append(np.r_[token[1:], np.full(len(ends), tokenizer.eos_id)])
        rows, columns, nexts = (torch.from_numpy(np.concatenate(x)).cuda() for x in (rows, columns, nexts))
        node, where = torch.unique(rows * width + columns, return_inverse=True)
        out, order = torch.empty(len(nexts), dtype=torch.float64, device="cuda"), torch.argsort(where)
        flat = hidden.reshape(-1, hidden.shape[-1])
        bounds = torch.searchsorted(where[order], torch.arange(0, len(node) + a.head_chunk, a.head_chunk, device="cuda"))
        for k in range(0, len(node), a.head_chunk):
            logits = head(flat[node[k : k + a.head_chunk]])
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            pick = order[bounds[k // a.head_chunk] : bounds[k // a.head_chunk + 1]]
            out[pick] = torch.log_softmax(logits.float(), -1)[where[pick] - k, nexts[pick]].double()
        return out.cpu().numpy()

    done, current = 0, []

    def stop(*_):  # the time limit of the job: give the piece back
        for f in current:
            f.unlink(missing_ok=True)
        sys.exit(1)

    signal.signal(signal.SIGTERM, stop)
    for k, utterances in [*enumerate(work), *enumerate(work)]:  # the second time for pieces that other jobs have given back
        target, lock = folder / f"{k:02d}.npz", folder / f"{k:02d}.lock"
        if target.exists():
            continue
        if not a.check:
            if lock.exists() and time.time() - lock.stat().st_mtime > a.stale * 60:  # its job was stopped
                lock.unlink(missing_ok=True)
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            current[:] = [lock]
        utterances, start = utterances[: a.limit], time.time()
        ids = np.concatenate(utterances)
        coded = encode(tokenizer, texts.take(ids).to_pylist())
        sizes = np.cumsum([0, *map(len, utterances)])
        trees = [tree([tuple(s[:-1]) for s in coded[i:j]]) for i, j in zip(sizes[:-1], sizes[1:])]  # without the end mark
        score, order, at, nodes = np.full(len(ids), np.nan), sorted(range(len(trees)), key=lambda i: -len(trees[i][0])), 0, 0
        while at < len(order):
            width = len(trees[order[at]][0])
            count = max(1, min(a.budget // width, int(a.attention * 1e9 / (4 * heads * width * width))))
            batch = [trees[i] for i in order[at : at + count]]
            values, begin = forward(batch), 0
            for i, (token, _, _, paths) in zip(order[at : at + count], batch):
                step = np.r_[0.0, values[begin : begin + len(token) - 1]]
                ends = values[begin + len(token) - 1 : begin + len(token) - 1 + len(paths)]
                begin += len(token) - 1 + len(paths)
                score[sizes[i] : sizes[i + 1]] = [step[p].sum() + e for p, e in zip(paths, ends)]
                nodes += len(token)
            at += count
        assert np.isfinite(score).all()
        seconds = time.time() - start
        print(f"piece {k}: {len(utterances)} utterances, {len(ids)} hypotheses, {sum(map(len, coded))} tokens, {nodes} nodes in {seconds:.0f} s ({nodes / seconds:.0f} nodes/s)", flush=True)
        if a.save:
            np.savez(a.save, ids=ids, score=score, sizes=sizes)
        if a.check == "none":
            return
        if a.check:
            known = np.load(a.check, mmap_mode="r")[ids]
            d = score - known
            best = [np.argmax(score[i:j]) == np.argmax(known[i:j]) for i, j in zip(sizes[:-1], sizes[1:])]
            print(f"difference to {Path(a.check).name}: mean {d.mean():+.4f}, standard deviation {d.std():.4f}, largest {np.abs(d).max():.3f} (scores {known.min():.0f} to {known.max():.0f}); same best hypothesis in {100 * np.mean(best):.1f} % of the lists", flush=True)
            return
        np.savez(str(target) + ".part.npz", ids=ids, score=score)
        os.replace(str(target) + ".part.npz", target)
        done += 1
        lock.unlink(missing_ok=True)
    print(f"{done} pieces done by this job; {len(list(folder.glob('*.npz')))} of {PIECES} are ready", flush=True)


def join(lists, name):
    files = sorted((PAPER / f"scores/trie/{lists}/{name}").glob("[0-9][0-9].npz"))
    print(name, len(files), "of", PIECES, "pieces")
    if len(files) < PIECES:
        return
    size = pq.ParquetFile(PAPER / "work/texts.parquet").metadata.num_rows
    # A text can stand in the lists of several utterances, and its scores then differ a little, because they were calculated in different trees. Their mean is
    # taken for the development set and for the test sets separately, so that no test list has an influence on the choice of the weights.
    dev = development(lists)
    data = [np.load(f) for f in files]
    assert all((d["ids"] == i).all() for d, (i, _) in zip(data, dev, strict=True))
    for ending, part in (("", False), (".dev", True)):
        total, count = np.zeros(size), np.zeros(size, int)
        for d, (_, mask) in zip(data, dev):
            np.add.at(total, d["ids"][mask == part], d["score"][mask == part])
            np.add.at(count, d["ids"][mask == part], 1)
        used = count > 0
        score = np.where(used, total / np.maximum(count, 1), np.nan)[: np.flatnonzero(used)[-1] + 1]
        out = PAPER / ("scores" if lists == "plain" else f"scores/{lists}") / f"{name}{ending}.npy"
        out.parent.mkdir(exist_ok=True)
        np.save(out, score)
        print(out, int(used.sum()), "texts")


def free(lists, name, stale=8):
    """Is there a piece that is neither finished nor taken by a running job?"""
    folder = PAPER / f"scores/trie/{lists}/{name}"
    taken = lambda f: f.exists() and time.time() - f.stat().st_mtime < stale * 60  # noqa: E731
    return any(not (folder / f"{k:02d}.npz").exists() and not taken(folder / f"{k:02d}.lock") for k in range(PIECES))


def follow():
    """Start this program again with the next model of the queue that has free pieces."""
    queue = PAPER / "work/trie_queue.txt"
    for line in queue.read_text().splitlines() if queue.exists() else []:
        words = line.split()
        if len(words) >= 4 and not line.startswith("#") and (PAPER / f"lists/{words[2]}_clean.parquet").exists() and free(*words[2:4]):
            print("next model:", line, flush=True)
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *words])
    print("no unfinished model in the queue", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--join":
        join(*sys.argv[2:4])
    else:
        p = argparse.ArgumentParser()
        for x in ("llm", "tokenizer", "lists", "name"):
            p.add_argument(x)
        p.add_argument("--limit", type=int)
        p.add_argument("--check", help="scores to compare with (one piece only)")
        p.add_argument("--save", help="with --check: file for the scores of this piece")
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--eager", action="store_true", help="attention of the library in the precision of the model")
        p.add_argument("--budget", type=int, default=16384, help="nodes in a batch")
        p.add_argument("--attention", type=float, default=4, help="GB for the attention scores of a layer")
        p.add_argument("--head-chunk", type=int, default=4096)
        p.add_argument("--stale", type=float, default=8, help="minutes after which a started piece is given to another job")
        a = p.parse_args()
        if a.check or free(a.lists, a.name, a.stale):
            main(a)
        if not a.check:
            follow()
