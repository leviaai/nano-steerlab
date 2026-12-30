PORT=18081; src=open('/workspace/lab/first/same.py').read().split('Q=L.TEST')[0]; exec(src)
# (as it ran on the trial machine: same.py held ask(): one greedy request to a server with these vectors)
Q=['What is the capital of France? Output it in French.','Say "good morning, how are you?" in French.','Translate to French: The cat sleeps on the chair.','How do you say thank you in French?','Write a short French poem about rain.','Give me three French words for food and their meaning.','Conjugate the French verb être in the present.','What does "bonjour tout le monde" mean?','Traduis en anglais : le chat dort.','Bonjour !','Corrige cette phrase : je suis aller au marché.','Écris une fonction Python qui additionne deux nombres.']
W=dict(vector='fr_b29_what',scale=-4,when='fr_b26_when')
for n,s in dict(off=False,gate=W,words=dict(W,rewind=dict(write='In short,'))).items():
    with ThreadPoolExecutor(12) as e: R=list(e.map(lambda q:ask(PORT,q,s,400),Q))
    print('==',n); [print('  ',q[:34],'|',(r[0] or '')[:125].replace('\n',' '),r[2:]) for q,r in zip(Q,R)]
