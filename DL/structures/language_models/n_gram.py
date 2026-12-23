import random
import json
import ast

class NGram():

    def __init__(self, tokens, n:int=2):
        """Its inteded to work with token IDs produced by my tokenizer"""
        self.n = n
        self.cont = {} #  countinuation lookup that bases on self.c [(seq): [(suffix, count), (suffix2, count2), etc...]]
        if tokens is not None:
            c = {}
            tokens_tuple = (tokens[i:] for i in range(n))
            for seq in zip(*tokens_tuple):
                if seq not in c:
                    c[seq] = 1
                else:
                    c[seq] += 1

            if self.n >= 2:
                for k, v in c.items():
                    prefix = k[:-1]
                    suffix = k[-1]
                    if prefix in self.cont:
                        self.cont[prefix].append((suffix, v))
                    else:
                        self.cont[prefix] = [(suffix, v)]
            else:
                self.cont = c

        else:

            raise Exception("Training tokens were not provided as well as path to already trained dicts")

    def sample(self, prefix: list[int], num_tokens: int, rng: random.Random):
        """According to the occurence in training_set, model will sample the continuation of a prompt"""
        
        out = list(prefix)
        for _ in range(num_tokens):

            new_token_id = self.sample_one(out, rng, n_gram=self.n)
            out.append(new_token_id)

        return out

    def sample_one(self, prefix: list[int], rng: random.Random, n_gram: int):
        """Sample from matching contexts, backing off when necessary."""
        
        if not self.cont:
            raise ValueError("No continuations available.")

        if self.n == 1:
            tokens, weights = zip(
                *((key[0], count) for key, count in self.cont.items())
            )
            return rng.choices(tokens, weights=weights, k=1)[0]

        context_size = n_gram - 1
        context = tuple(prefix[-context_size:]) if context_size else ()

        possibilities = []
        for key, options in self.cont.items():
            if context_size == 0 or key[-context_size:] == context:
                possibilities.extend(options)

        if possibilities:
            tokens, weights = zip(*possibilities)
            return rng.choices(tokens, weights=weights, k=1)[0]

        return self.sample_one(prefix, rng, n_gram - 1)
