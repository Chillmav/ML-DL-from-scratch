# https://github.com/karpathy/minbpe/blob/master/exercise.md exercise that inspired me to code up my tokenizer.
import json 
import ast
import regex

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

class BasicTokenizer(): # Character Encoding: UTF-8

    def __init__(self, regex=None, vocab_size=1024, specials=("<bos>", "<eos>")):
        self.merges = {} # example entry: (240, 255): 256
        self.vocab = {}
        self.regex = regex
        self.vocab_size = vocab_size
        if specials:
            self.vocab_size -= len(specials)

        self.specials = {s: self.vocab_size + i for i, s in enumerate(specials)}


    def train(self, text):
        self.merges.clear()
        
        if not self.regex:
            chunks = [
            list(chunk.encode("utf-8"))
            for chunk in text.splitlines(keepends=True) # thats split with '\n' but preserves '\n'
                    ]
        else:
            # Pre-tokenization according to self.regex
            text = regex.findall(self.regex, text) # ['Copy', ' dads', etc]
            chunks = [list(chunk.encode('utf-8')) for chunk in text]

        for i in range(256, self.vocab_size): # i is our new token_id
            pairs_freq = {}
            for chunk in chunks:
                for w in zip(chunk, chunk[1:]):
                    if w in pairs_freq:
                        pairs_freq[w] += 1
                    else:
                        pairs_freq[w] = 1

            # okay so we have our dict with pairs_freq and now we take the most frequent pair to create a new token:

            pair = self.keywithmaxminval(pairs_freq)

            # merging:

            self.merge_pair(pair, chunks, i)

        self.save_merges()
        self.build_vocab()

    def encode(self, text, bos=True, eos=False): # rank rule

        """BOS should be used for generation prompts, EOS for complete training documents"""
        if not self.regex:
            chunks = [
            list(chunk.encode("utf-8"))
            for chunk in text.splitlines(keepends=True) # thats split with '\n' but preserves '\n'
                    ]
        else:
            # Pre-tokenization according to self.regex
            text = regex.findall(self.regex, text) # ['Copy', ' dads', etc]
            chunks = [list(chunk.encode('utf-8')) for chunk in text]

        def pairs_spotting(chunk) -> dict:
            pairs = {}
            i = 0
            while i < len(chunk) - 1:
                p = (chunk[i], chunk[i+1])

                if p not in pairs and p in self.merges:
                    pairs[p] = self.merges[p]
                i += 1
            return pairs

        for chunk_id, chunk in enumerate(chunks):
            j = 0
            while True:

                pairs = pairs_spotting(chunk)
                if not pairs:
                    break
                pair = self.keywithmaxminval(pairs, key=min)
                new_chunk = self.merge_pair_in_chunk(pair, chunk, self.merges[pair])
                chunk = new_chunk
                j += 1
            chunks[chunk_id] = chunk

        out = [token_id for chunk in chunks for token_id in chunk]
        if self.specials:
            if bos:
                out = [self.specials["<bos>"]] + out
            if eos:
                out += [self.specials["<eos>"]]
            
        return out

    def decode(self, token_ids: list[int], skip_specials=True):
        """Using vocab, this function decodes tokens back to UTF-8 repr of text"""

        if skip_specials:
            combined = b"".join(self.vocab[token_id] for token_id in token_ids 
                                if token_id not in (self.specials.values()))
        else:
            combined = b"".join(self.vocab[token_id] for token_id in token_ids)
        
        return combined.decode("utf-8")

    def keywithmaxminval(self, d, key=max):
                
        # pair = max(pairs_freq, key= pairs_freq.get)

        # faster way:

        v = list(d.values())
        k = list(d.keys())
        return k[v.index(key(v))]

    def merge_pair(self, pair, chunks: list[list], token_id):

        self.merges[pair] = token_id
        
        for chunk_id, chunk in enumerate(chunks):
            new_chunk = self.merge_pair_in_chunk(pair, chunk, token_id)
            chunks[chunk_id] = new_chunk

    def merge_pair_in_chunk(self, pair, chunk: list[int], token_id):

        iterator = enumerate(zip(chunk, chunk[1:]))
        tokens_to_consume = len(chunk)
        new_chunk = []
        for i, p in iterator:
            if p == pair:
                new_chunk.append(token_id)
                next(iterator, None)
                tokens_to_consume -= 2
            else:
                new_chunk.append(chunk[i])
                tokens_to_consume -= 1

        if tokens_to_consume:
            new_chunk.append(chunk[-1])

        return new_chunk
    
    def save_merges(self):

        suffix = "_re" if self.regex else "_basic"

        filename = f"merges_{self.vocab_size + len(self.specials)}{suffix}.json"
        with open(filename, 'w') as fp:
            json.dump({str(k): v for k, v in self.merges.items()}, fp)

    def load_merges(self, path):

        with open(path, "r") as f:
            self.merges = {
                ast.literal_eval(k): v
                for k, v in json.load(f).items()
            }  

            self.build_vocab()

    def build_vocab(self):
        
        for i in range(256):
            self.vocab[i] = bytes([i])
        reversed_merges = {v: k for k, v in self.merges.items()}

        for token_id, parts in reversed_merges.items():
            l, r = parts
            self.vocab[token_id] = self.vocab[l] + self.vocab[r]

        reversed_specials = {v: k for k, v in self.specials.items()}

        for token_id, special in reversed_specials.items(): # {1025: <eos>, ...}
            self.vocab[token_id] = special.encode("utf-8")

    def get_vocab(self):

        if not self.vocab:
            self.build_vocab()

        return self.vocab 




    
    
