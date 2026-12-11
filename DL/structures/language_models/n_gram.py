import random
class NGram():

    def __init__(self, tokens, n:int=2):
        """Its inteded to work with token IDs produced by my tokenizer"""
        self.n = n
        self.c = {} # counts n_sequence occurences
        self.cont = {} # countinuation lookup that bases on self.c [(seq): [(suffix, count), (suffix2, count2), etc...]]
        tokens_tuple = (tokens[i:] for i in range(n))
        for seq in zip(*tokens_tuple):
            if seq not in self.c:
                self.c[seq] = 1
            else:
                self.c[seq] += 1

        if self.n >= 2:
            for k, v in self.c.items():
                prefix = k[:-1]
                suffix = k[-1]
                if prefix in self.cont:
                    self.cont[prefix].append((suffix, v))
                else:
                    self.cont[prefix] = [(suffix, v)]
        else:
            self.cont = self.c

    def sample(self, prefix: list[int], num_tokens: int, rng: random.Random):
        """According to the occurence in training_set, model will sample the continuation of a prompt"""
        out = list(prefix)
        for _ in range(num_tokens):
            ctx = tuple(out[-self.n + 1:]) # n - 1 prefix
            if ctx in self.cont:
                possibilities = [option for option in self.cont[ctx]]
                choice = rng.choices([option[0] for option in possibilities], [option[1] for option in possibilities])
            else:
                print(f"{ctx} didn't occur in training_set for this n_gram")
                break
            out.append(choice[0])

        return out