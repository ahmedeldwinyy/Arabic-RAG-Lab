import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from arabic_rag.generate import ExtractiveGenerator, OllamaGenerator, ollama_models

CONTEXTS = [
    ("c1", "تم تأسيس جامعة القاهرة في 21 ديسمبر 1908 تحت اسم جامعة فؤاد الأول. "
           "وتعد ثاني أقدم الجامعات المصرية بعد جامعة الأزهر."),
    ("c2", "دلتا النيل تقع في شمال مصر وتشغل 240 كيلومترا على ساحل البحر المتوسط."),
]


def test_extractive_generator_quotes_and_cites():
    generator = ExtractiveGenerator(max_sentences=1, idf={})
    answer = generator.generate("في أي تاريخ تأسست جامعة القاهرة؟", CONTEXTS)
    assert answer.mode == "extractive"
    assert "1908" in answer.text
    assert answer.text.strip().endswith("[1]")
    assert answer.citations == ["c1"]


def test_extractive_generator_drops_duplicate_sentences():
    repeated = [
        ("c1", "نهر النيل يبلغ طوله حوالي 6650 كم ويغطي حوضه إحدى عشرة دولة."),
        ("c2", "نهر النيل يبلغ طوله حوالي 6650 كم ويغطي حوضه إحدى عشرة دولة."),
    ]
    answer = ExtractiveGenerator(max_sentences=3).generate("كم يبلغ طول نهر النيل؟", repeated)
    assert answer.text.count("6650") == 1


def test_extractive_generator_returns_an_honest_empty_answer():
    answer = ExtractiveGenerator(max_sentences=2).generate("سؤال", [])
    assert "لا توجد معلومات كافية" in answer.text
    assert answer.citations == []


class _StubOllama(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        body = json.dumps({"models": [{"name": "qwen2.5:0.5b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        payload = {"response": "تأسست جامعة القاهرة في 21 ديسمبر 1908 [1]."}
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence test output
        return


def test_ollama_generator_parses_response_and_citations():
    server = HTTPServer(("127.0.0.1", 0), _StubOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        assert ollama_models(url) == ["qwen2.5:0.5b"]
        generator = OllamaGenerator(url, "qwen2.5:0.5b", timeout=10)
        answer = generator.generate("متى تأسست جامعة القاهرة؟", CONTEXTS)
        assert answer.mode == "ollama"
        assert "1908" in answer.text
        assert answer.citations == ["c1"]
    finally:
        server.shutdown()
        server.server_close()


def test_ollama_models_returns_empty_when_unreachable():
    assert ollama_models("http://127.0.0.1:9", timeout=0.5) == []
