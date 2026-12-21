"""Run without a model: python -m unittest test_game_bridge"""
import http.client
import json
import threading
import unittest
from game_bridge import GameBridge, finish_job, validate_state, quest_messages


class GameLinkTests(unittest.TestCase):
    def setUp(self):
        self.bridge = GameBridge()
        self.bridge.start(port=0)
        self.port = self.bridge.server.server_address[1]

    def tearDown(self):
        self.bridge.stop()

    def request(self, method, path, data=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, json.dumps(data) if data is not None else None,
                         {"Content-Type": "application/json"})
            result = conn.getresponse()
            return result.status, json.loads(result.read())
        finally:
            conn.close()

    def test_health(self):
        self.assertEqual(self.request("GET", "/health")[0], 200)

    def test_invalid(self):
        self.assertEqual(self.request("POST", "/quest", {"level": "Maze"})[0], 400)
        with self.assertRaises(ValueError):
            validate_state({"level": "Maze", "event": "Start", "health": True})

    def test_request_and_busy(self):
        answers = []
        state = {"level": "Maze1", "event": "Player entered the maze", "health": 100,
                 "request": "mission"}
        worker = threading.Thread(target=lambda: answers.append(self.request("POST", "/quest", state)))
        worker.start()
        received, future = self.bridge.jobs.get(timeout=3)
        self.assertEqual(received, state)
        self.assertEqual(json.loads(quest_messages(received)[1]["content"]), state)
        self.assertEqual(self.request("POST", "/quest", state)[0], 503)
        finish_job(future, 200, {"answer": "Explore the maze and locate the exit."})
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(answers, [(200, {"answer": "Explore the maze and locate the exit."})])


if __name__ == "__main__":
    unittest.main()
