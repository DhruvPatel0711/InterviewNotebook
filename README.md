# InterviewNotebook 📓

A fast, local-first flashcard and quiz application designed for practicing Machine Learning, Data Science, and Engineering Aptitude questions. Features a warm, "marker-notebook" aesthetic with a responsive design, tailored for distraction-free daily practice.

## Features

- **Dual-Mode Practice**: 
  - **Aptitude (MCQ)**: Timed-style multiple-choice questions with instant feedback.
  - **Machine Learning (Flashcards/Self-Assess)**: Spaced repetition style learning. Read a concept, flip to reveal the answer, and mark whether you "Knew it" or "Didn't know it".
- **Spaced Repetition Flashcards**: A dedicated study tab lets you filter ML concepts by topic and difficulty, while tracking which topics you've "Mastered" vs are "Still Reviewing".
- **Exhaustive Question Tracking**: The app tracks exactly which questions you've answered to ensure you don't see repeats until you've cleared an entire topic's question pool.
- **Persistent Sessions**: Quiz states are saved locally in the browser. You can safely close the tab or refresh without losing your mid-quiz progress.
- **Analytics Dashboard**: Tracks all your attempts in an SQLite database and visually graphs your weakest topics so you know exactly what to study next.

## Tech Stack

- **Backend**: Python, Flask, SQLite3
- **Frontend**: Vanilla HTML5, CSS3, JavaScript (No heavy frameworks)
- **Architecture**: Single Page Application (SPA) interfacing with JSON REST APIs.

## Installation & Usage

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/InterviewNotebook.git
   cd InterviewNotebook
   ```

2. **Run the Application**:
   Ensure you have Python 3 installed. No external pip libraries are strictly required beyond `Flask`.
   ```bash
   pip install Flask
   python app.py
   ```

3. **Open in Browser**:
   Navigate to `http://127.0.0.1:5000/`

## Data Configuration

The app pulls questions from local CSV and JSON files stored in the `Data/` directory.
- `Data/Aptitude/` contains the engineering MCQ files.
- `Data/ML/` contains the Machine Learning interview questions.

*Note: Datasets are required to run the quiz features but may not be included in this repository depending on the source licenses.*

## License

MIT License
