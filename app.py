import csv
import html
import math
import re
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam_emails.csv"
HOST = "127.0.0.1"
PORT = 5000


class NaiveBayesSpamClassifier:
    def __init__(self):
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.vocabulary = set()

    @staticmethod
    def tokenize(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def train(self, rows):
        for label, message in rows:
            words = self.tokenize(message)
            self.class_counts[label] += 1
            self.word_counts[label].update(words)
            self.total_words[label] += len(words)
            self.vocabulary.update(words)

    def predict(self, message):
        words = self.tokenize(message)
        scores = {}
        total_messages = sum(self.class_counts.values())
        vocab_size = max(len(self.vocabulary), 1)

        for label in self.class_counts:
            prior = math.log(self.class_counts[label] / total_messages)
            likelihood = 0
            for word in words:
                word_frequency = self.word_counts[label][word] + 1
                denominator = self.total_words[label] + vocab_size
                likelihood += math.log(word_frequency / denominator)
            scores[label] = prior + likelihood

        prediction = max(scores, key=scores.get)
        confidence = self._confidence(scores, prediction)
        return prediction, confidence

    @staticmethod
    def _confidence(scores, prediction):
        highest = max(scores.values())
        exp_scores = {label: math.exp(score - highest) for label, score in scores.items()}
        total = sum(exp_scores.values())
        return round((exp_scores[prediction] / total) * 100, 2)


def load_dataset():
    rows = []
    with DATA_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append((row["label"].strip(), row["message"].strip()))
    return rows


def calculate_accuracy(classifier, rows):
    correct = 0
    for label, message in rows:
        prediction, _ = classifier.predict(message)
        if prediction == label:
            correct += 1
    return round((correct / len(rows)) * 100, 2)


def build_classifier():
    rows = load_dataset()
    classifier = NaiveBayesSpamClassifier()
    classifier.train(rows)
    return classifier, rows, calculate_accuracy(classifier, rows)


CLASSIFIER, TRAINING_ROWS, ACCURACY = build_classifier()


def render_page(email_text="", result=None):
    escaped_email = html.escape(email_text)
    spam_sample = html.escape(
        "Congratulations! You have won a free cash prize. Click the link now to claim your reward before midnight."
    )
    ham_sample = html.escape(
        "Hi team, please review the project report and send your feedback before tomorrow's meeting."
    )
    if result:
        label = html.escape(result["label"].upper())
        badge_class = "spam" if result["is_spam"] else "ham"
        detail = (
            "This message looks suspicious and should be filtered into spam."
            if result["is_spam"]
            else "This message looks like a normal email."
        )
        result_html = f"""
            <div class="badge {badge_class}">{label}</div>
            <p class="confidence">Confidence: {result["confidence"]}%</p>
            <p>{detail}</p>
        """
    else:
        result_html = '<p class="empty">Your classification result will appear here.</p>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Spam Email Classifier</title>
    <link rel="stylesheet" href="/static/style.css">
</head>
<body>
    <main class="page">
        <section class="hero">
            <div>
                <p class="eyebrow">Machine Learning Project</p>
                <h1>Spam Email Classifier</h1>
                <p class="subtitle">Paste any email message and the trained Naive Bayes model will classify it as spam or safe mail.</p>
            </div>
            <div class="stats">
                <div><span>{ACCURACY}%</span><small>Training Accuracy</small></div>
                <div><span>{len(TRAINING_ROWS)}</span><small>Training Emails</small></div>
            </div>
        </section>

        <section class="workspace">
            <form method="POST" class="classifier-card">
                <label for="email_text">Email Content</label>
                <textarea id="email_text" name="email_text" rows="12" placeholder="Example: Congratulations! You won a free gift card. Claim your prize now...">{escaped_email}</textarea>
                <div class="actions">
                    <button type="submit">Classify Email</button>
                    <a href="/">Clear</a>
                </div>
            </form>

            <aside class="result-card">
                <h2>Prediction Result</h2>
                {result_html}
            </aside>
        </section>

        <section class="sample-panel">
            <div class="sample-header">
                <div>
                    <p class="eyebrow">Try Sample Email</p>
                    <h2>Use ready-made examples</h2>
                </div>
                <p>Click a sample, then classify it to see how the model responds.</p>
            </div>
            <div class="sample-grid">
                <button type="button" class="sample-card spam-sample" data-sample="{spam_sample}">
                    <strong>Spam Sample</strong>
                    <span>Free prize claim message with urgent promotional words.</span>
                </button>
                <button type="button" class="sample-card ham-sample" data-sample="{ham_sample}">
                    <strong>Normal Email Sample</strong>
                    <span>Project update message written like a regular email.</span>
                </button>
            </div>
        </section>

        <section class="info">
            <div>
                <h2>How It Works</h2>
                <p>The application tokenizes email text, learns spam and ham word patterns, and applies Multinomial Naive Bayes with Laplace smoothing.</p>
            </div>
            <div>
                <h2>Project Features</h2>
                <ul>
                    <li>Complete working Python website</li>
                    <li>No external package installation required</li>
                    <li>Naive Bayes classification model</li>
                    <li>Spam and ham confidence score</li>
                    <li>CSV dataset included</li>
                </ul>
            </div>
        </section>
    </main>
    <script>
        const emailBox = document.getElementById("email_text");
        document.querySelectorAll(".sample-card").forEach((button) => {{
            button.addEventListener("click", () => {{
                emailBox.value = button.dataset.sample;
                emailBox.focus();
                emailBox.scrollIntoView({{ behavior: "smooth", block: "center" }});
            }});
        }});
    </script>
</body>
</html>"""


class SpamRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(render_page())
        elif self.path == "/static/style.css":
            css = (BASE_DIR / "static" / "style.css").read_text(encoding="utf-8")
            self._send_response(css, "text/css")
        else:
            self.send_error(404, "Page not found")

    def do_POST(self):
        if self.path != "/":
            self.send_error(404, "Page not found")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")
        email_text = parse_qs(body).get("email_text", [""])[0].strip()

        if email_text:
            label, confidence = CLASSIFIER.predict(email_text)
            result = {"label": label, "confidence": confidence, "is_spam": label == "spam"}
        else:
            result = {"label": "Enter email content", "confidence": 0, "is_spam": False}

        self._send_html(render_page(email_text, result))

    def _send_html(self, content):
        self._send_response(content, "text/html; charset=utf-8")

    def _send_response(self, content, content_type):
        encoded = content.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


if __name__ == "__main__":
    print(f"Spam Email Classifier running at http://{HOST}:{PORT}")
    HTTPServer((HOST, PORT), SpamRequestHandler).serve_forever()
