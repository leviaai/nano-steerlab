import sys,os,paths; sys.path.insert(0,os.path.join(paths.ENGINE,'server'))
from formats import tekken
from tokenizers import Tokenizer
T=Tokenizer.from_str(tekken.tokenizer_json(os.path.join(paths.MODEL,'tekken.json'))[0])
ids=lambda s: T.encode(s,add_special_tokens=False).ids
