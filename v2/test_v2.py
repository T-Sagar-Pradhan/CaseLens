import json, unittest
from engine import classify, META, PUBLIC
from fastapi.testclient import TestClient
from server import app
class TestCase(unittest.TestCase):
    def test_parity(self):
        for row in json.loads((PUBLIC/'parity.json').read_text()):
            p=classify(row['text'],0)
            self.assertEqual(p['ranked'][0]['label'],row['label'])
            self.assertAlmostEqual(p['confidence'],row['confidence'],places=8)
    def test_guard(self):
        self.assertEqual(classify('Someone else used my stolen card',0)['route'],'human_review')
        self.assertEqual(classify('☀',0)['route'],'human_review')
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get('/api/health').status_code,200)
        self.assertEqual(c.post('/api/classify',json={'text':'My card was stolen'}).json()['route'],'human_review')
        self.assertEqual(c.post('/api/classify',json={'text':'x'*2001}).status_code,422)
        self.assertEqual(c.get('/').status_code,200)
if __name__=='__main__':unittest.main()
