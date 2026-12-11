# Шаг 1. Загрузите документы и индекс
import json
import os
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open('knowledge.json',encoding='utf-8') as f:
    docs = json.load(f)
vec = TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5))
index = vec.fit_transform([d['text'] for d in docs])
print('Документов:',len(docs),'форма:',index.shape)

# Шаг 2. Найдите лучшие совпадения
def retrieve(question,k=2):
    scores = cosine_similarity(vec.transform([question]),index)[0]
    order = scores.argsort()[::-1][:k]
    return [(docs[i],float(scores[i])) for i in order]

def answer(question):
    hits = retrieve(question)
    if not hits or hits[0][1] < 0.15:
        return 'Нет данных в базе знаний'
    doc, score = hits[0]
    return f"[{doc['id']}] {doc['text']} (score={score:.2f})"

for q in ['Как забронировать игровое место?',
          'Как вернуть билет?', 'квазипиксель']:
    print(q, '->',answer(q))

# Шаг 3. Подготовьте контекст для генерации
def make_prompt(question):
    hits = retrieve(question)
    if hits[0][1] < 0.15:
        return None
    context = '\n'.join(f"[{d['id']}] {d['text']}" for d,s in hits if s>=0.15)
    return ('Ответь только по контексту, укажи id источника. '
            'Если ответа нет, скажи об этом.\nКонтекст:\n' +
            context + '\nВопрос: '+question)
prompt = make_prompt('Как вернуть билет?')
print('Контекст для LLM:',prompt)
if prompt and os.getenv('REAL_LLM')=='1':
    try:
        response = requests.post('http://127.0.0.1:11434/api/chat',
            json={'model':os.getenv('OLLAMA_MODEL','qwen2.5:0.5b'),
                  'messages':[{'role':'user','content':prompt}],
                  'stream':False},timeout=90)
        response.raise_for_status()
        print('LLM:',response.json()['message']['content'])
    except (requests.RequestException,KeyError,ValueError):
        print('LLM недоступна; используйте извлечённый текст')
