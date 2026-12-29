"""A causal LLM that scores all hypotheses of a list together and calculates their shared beginnings once (the method of trie_score.py), as a class for
the speed measurement. score(lists of texts) returns one array of log-likelihoods per list."""
import numpy as np
import torch
from transformers import AttentionInterface, AutoModelForCausalLM

from trie_score import ancestors, attention, tree


class TreeScorer:
    def __init__(self, name, tokenizer, budget=16384, attention_gb=4, head_chunk=4096):
        AttentionInterface.register("tree", attention)
        self.model = AutoModelForCausalLM.from_pretrained(name, is_decoder=True, attn_implementation="eager", dtype=torch.bfloat16, device_map={"": 0}).eval()
        self.tokenizer, self.decoder, self.head = tokenizer, self.model.get_decoder(), self.model.get_output_embeddings()
        config = self.model.config.get_text_config()
        self.decoder.config._attn_implementation = config._attn_implementation = "tree"
        self.cap, self.heads = getattr(config, "final_logit_softcapping", None), config.num_attention_heads
        self.dictionary = "Gemma" in type(self.decoder).__name__
        self.budget, self.attention_gb, self.head_chunk = budget, attention_gb, head_chunk

    @torch.inference_mode()
    def forward(self, batch):
        width = max(len(t[0]) for t in batch)
        tokens, position = np.zeros((len(batch), width), np.int64), np.zeros((len(batch), width), np.int64)
        see = np.zeros((len(batch), width, width), bool)
        see[:, np.arange(width), np.arange(width)] = True
        rows, columns, nexts = [], [], []
        for i, (token, parent, depth, paths) in enumerate(batch):
            n, ends = len(token), np.array([p[-1] for p in paths])
            tokens[i, :n], position[i, :n], see[i, :n, :n] = token, depth, ancestors(parent, depth) if n > 1 else True
            rows.append(np.full(n - 1 + len(ends), i))
            columns.append(np.r_[parent[1:], ends])
            nexts.append(np.r_[token[1:], np.full(len(ends), self.tokenizer.eos_id)])
        cuda = lambda x: torch.from_numpy(x).cuda()  # noqa: E731
        mask = cuda(see)[:, None]
        hidden = self.decoder(input_ids=cuda(tokens), attention_mask={"full_attention": mask, "sliding_attention": mask} if self.dictionary else mask, position_ids=cuda(position), use_cache=False).last_hidden_state
        rows, columns, nexts = (cuda(np.concatenate(x)) for x in (rows, columns, nexts))
        node, where = torch.unique(rows * width + columns, return_inverse=True)
        flat, out = hidden.reshape(-1, hidden.shape[-1]), torch.empty(len(nexts), dtype=torch.float64, device="cuda")
        order = torch.argsort(where)
        bounds = torch.searchsorted(where[order], torch.arange(0, len(node) + self.head_chunk, self.head_chunk, device="cuda"))
        for k in range(0, len(node), self.head_chunk):
            logits = self.head(flat[node[k : k + self.head_chunk]])
            if self.cap is not None:
                logits = torch.tanh(logits / self.cap) * self.cap
            pick = order[bounds[k // self.head_chunk] : bounds[k // self.head_chunk + 1]]
            out[pick] = torch.log_softmax(logits.float(), -1)[where[pick] - k, nexts[pick]].double()
        return out.cpu().numpy()

    def score(self, lists):
        coded = self.tokenizer.tokenizer([t for x in lists for t in x], add_special_tokens=False, return_attention_mask=False)["input_ids"]
        ends = np.cumsum([0, *map(len, lists)])
        trees = [tree([(self.tokenizer.bos_id, *s) for s in coded[i:j]]) for i, j in zip(ends[:-1], ends[1:])]
        order, at, out = sorted(range(len(trees)), key=lambda i: -len(trees[i][0])), 0, [None] * len(trees)
        while at < len(order):
            width = len(trees[order[at]][0])
            count = max(1, min(self.budget // width, int(self.attention_gb * 1e9 / (4 * self.heads * width * width))))
            part, begin = order[at : at + count], 0
            values = self.forward([trees[i] for i in part])
            for i in part:
                token, _, _, paths = trees[i]
                step = np.r_[0.0, values[begin : begin + len(token) - 1]]
                last = values[begin + len(token) - 1 : begin + len(token) - 1 + len(paths)]
                begin += len(token) - 1 + len(paths)
                out[i] = np.array([step[p].sum() + e for p, e in zip(paths, last)])
            at += count
        return out
