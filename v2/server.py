from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from engine import classify, META, PUBLIC
app=FastAPI(title="CaseLens",version="2.0")
class Message(BaseModel):
    text: str=Field(min_length=1,max_length=2000)
    threshold: float=Field(default=META['metrics']['threshold'],ge=.0,le=1.)
@app.get('/api/health')
def health():return {'status':'ready','model':'banking77-svc-int8','intents':77}
@app.get('/api/metrics')
def metrics():return META['metrics']
@app.post('/api/classify')
def predict(message:Message):return classify(message.text,message.threshold)
app.mount('/',StaticFiles(directory=PUBLIC,html=True),name='web')
