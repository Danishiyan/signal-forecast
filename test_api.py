import unittest
from fastapi.testclient import TestClient
from api import app
from client import EXAMPLE


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(app))

    def test_health(self):
        self.assertEqual(self.client.get('/health').json()['status'], 'ready')

    def test_documentation(self):
        self.assertIn('/predict', self.client.get('/openapi.json').json()['paths'])

    def test_prediction(self):
        response = self.client.post('/predict', json={'snr_db': EXAMPLE})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertAlmostEqual(result['predicted_snr_db'], 14.611, places=3)
        self.assertEqual(result['horizon_ms'], 0.5)
        self.assertEqual(result['model'], 'phase9-lstm')

    def test_integer_readings(self):
        self.assertEqual(self.client.post('/predict', json={'snr_db': [12]*8}).status_code, 200)

    def test_bad_inputs(self):
        for body in [{}, {'snr_db': EXAMPLE, 'extra': 1},
                     *({'snr_db': x} for x in [EXAMPLE[:7], EXAMPLE+[0], [True]*8,
                                                ['1']*8, [None]*8, [1e100]*8])]:
            with self.subTest(body=body):
                self.assertEqual(self.client.post('/predict', json=body).status_code, 422)

    def test_bad_json_and_nonfinite(self):
        for bad in ['{', '{"snr_db":[NaN,1,2,3,4,5,6,7]}','{"snr_db":[1e500,1,2,3,4,5,6,7]}']:
            self.assertEqual(self.client.post('/predict', content=bad,
                             headers={'Content-Type':'application/json'}).status_code, 422)

    def test_dashboard(self):
        self.assertIn("Signal forecast", self.client.get("/").text)
        for path in ("style.css", "app.js"):
            self.assertEqual(self.client.get("/assets/" + path).status_code, 200)

    def test_dashboard_examples(self):
        traces = self.client.get("/assets/examples.json").json()
        self.assertEqual(set(traces), {"5", "15", "22.5", "30", "40"})
        for group in traces.values():
            self.assertEqual(len(group), 12)
            for row in group:
                self.assertEqual(len(row), 9)
                response = self.client.post("/predict", json={"snr_db": row[:8]})
                self.assertEqual(response.status_code, 200)
                self.assertIsInstance(response.json()["predicted_snr_db"], float)
