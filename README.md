# Spam Email Classifier

A complete machine learning web application that classifies email text as **spam** or **ham** using a Multinomial Naive Bayes classifier.

## Features

- Clean responsive web interface
- Naive Bayes spam classification model
- Confidence score for every prediction
- Included sample CSV dataset
- No external package installation required
- Ready for GitHub submission

## Tech Stack

- Python
- Python standard library
- HTML
- CSS

## Project Structure

```text
spam-email-classifier/
├── app.py
├── data/
│   └── spam_emails.csv
├── static/
│   └── style.css
├── requirements.txt
└── README.md
```

## How to Run

1. Open a terminal in the project folder.

2. Create a virtual environment.

```bash
python -m venv venv
```

3. Activate the virtual environment.

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

4. Start the website.

```bash
python app.py
```

5. Open the app in your browser.

```text
http://127.0.0.1:5000
```

## How the Model Works

The app loads email examples from `data/spam_emails.csv`. It tokenizes each message, learns the word distribution for spam and ham emails, then applies Multinomial Naive Bayes with Laplace smoothing. When a user submits new email content, the model predicts whether the message is spam or ham and displays a confidence score.

## Example Inputs

Spam example:

```text
Congratulations! You won a free gift card. Claim your prize now.
```

Ham example:

```text
Please review the attached report and send your feedback by tomorrow.
```

## Future Improvements

- Add a larger real-world email dataset
- Add user login and prediction history
- Compare Naive Bayes with SVM or logistic regression
- Deploy on Render, Railway, or PythonAnywhere

## Author

Created as an codec technologies internship machine learning project BY SACHIN s
