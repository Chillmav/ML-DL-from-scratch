from DL.structures.language_models.n_gram import NGram
from DL.utils.tokenization.tokenizer import BasicTokenizer
from random import Random

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

tokenizer = BasicTokenizer(regex=GPT4_SPLIT_PATTERN, vocab_size=1024)
with open("/mnt/data/pochodnia/ML-DL-from-scratch/DL/utils/tokenization/taylorswift.txt", "r") as f:
    text = "" # 185560 chars
    for line in f:
        text += line

tokenizer.load_merges("DL/utils/tokenization/merges_1022_re.json")
tokens = tokenizer.encode(text, bos=False, eos=False)
model = NGram(tokens, n=6)
rng = Random()

input = tokenizer.encode("I hate her")
out_tokens = model.sample(input, 50, rng)

out = tokenizer.decode(out_tokens, skip_specials=True)

print(out)