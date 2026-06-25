# PhishGuard — Real-Time Email Threat Monitor

PhishGuard is a hybrid machine learning and heuristic-based security tool designed to detect phishing attempts in email communications in real-time. Built with a responsive **premium dark UI**, it combines a Scikit-Learn Random Forest ensemble classifier with deep engineered email characteristics to identify high-risk payloads.

---

## 🚀 Key Features

* **Real-Time Threat Feed:** Emits live WebSocket scan updates to an interactive, beautiful dashboard built with Flask and Socket.IO.
* **Hybrid Classification Engine:** Employs a blended scoring system:
  * **Machine Learning (65% weight):** A Scikit-Learn Random Forest model combining sublinear TF-IDF word embeddings and 20 handcrafted behavioral features.
  * **Heuristics (35% weight):** Rules-based detection scoring url-to-domain consistency, suspicious top-level domains, IP usage, urgency, reward baiting, and credential harvesting vocabulary.
* **Multi-Source Monitoring:** 
  * **Manual Scan:** Paste raw headers + email content directly into the sidebar text field.
  * **Folder Watch:** Watches any local directory for new `.eml` or `.txt` mail files using `watchdog` to automatically process new additions.
  * **IMAP Inbox Watcher:** Connect directly to mailboxes (Gmail, Outlook, Yahoo, iCloud, or custom IMAP servers) for real-time incoming mail monitoring.
* **Performance Dashboard:** Visualizes model metrics (Accuracy, F1-Score, AUC-ROC) and renders a live interactive **Confusion Matrix** with precise metrics.

---

## 🛠️ Tech Stack

* **Backend:** Python, Flask, Flask-SocketIO, Gevent/Eventlet (concurrency), Watchdog (file watching), IMAPClient (inbox monitoring).
* **Machine Learning:** Scikit-Learn, NumPy, Pandas, SciPy.
* **Frontend:** Vanilla HTML5, CSS3 Custom Properties (CSS variables), JavaScript, Socket.IO client, Chart.js.

---

## 📦 Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/yourusername/phishguard.git
   cd phishguard
   ```

2. **Create a Virtual Environment:**
   ```bash
   python -m venv .venv
   # Activate on Windows:
   .venv\Scripts\activate
   # Activate on macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏋️ Training the Model

Before running the application, you must train the machine learning model. You have two options:

### Option A: Train on Real Public Data (Recommended)
Run the automated setup script. This downloads a real public SMS/Email spam dataset, extracts engineered features, trains the model, and writes the results:
```bash
python setup.py
```
*(If the download fails, the script automatically falls back to parsing any local `.eml` files placed under `emails/phishing/` and `emails/safe/`).*

### Option B: Train on Inline Templates
If you want to train the model quickly offline on local templates, run:
```bash
python train_model.py
```

### Advanced Model Comparisons
To compare multiple Scikit-Learn classifiers (Random Forest, Gradient Boosting, and Logistic Regression) and export advanced performance curves (Confusion Matrix, ROC, Precision-Recall curves) as images, run:
```bash
python phishing_detector.py
```
All charts will be saved to the `./output/` directory.

---

## 🖥️ Running the Web Dashboard

Once the model has been trained, launch the application:
```bash
python app.py
```
Open **`http://localhost:5000`** in your web browser.

* **Scan an Email:** Paste email contents in the sidebar and press **Analyze Email**.
* **Watch a Directory:** Paste a folder path (e.g. `C:\Users\Name\Desktop\incoming`) and click **Watch**. Drop `.eml` files in to see them pop up on the live feed.
* **Monitor Inbox:** Select your email provider, type your login details, and click **Connect**.
  * *Note: For Gmail/Outlook, you must use an **App Password** instead of your master account password.*

---

## 📁 Project Structure

```
├── app.py                # Flask server + WebSocket event broker
├── analyzer.py           # Feature analysis, scoring engine & ML prediction logic
├── features.py           # Engineered NLP and pattern features for model training
├── setup.py              # Real dataset downloader & main model training pipeline
├── train_model.py        # Local offline training fallback
├── phishing_detector.py  # Model comparison, hyperparameter tuning & evaluation charts
├── email_monitor.py      # Folder watchdog and IMAP polling loops
├── requirements.txt      # Python dependencies
├── static/
│   ├── app.js            # Real-time UI logic, socket handlers & Chart.js gauge
│   └── style.css         # Custom dark stylesheet (Glassmorphism & animations)
└── templates/
    └── index.html        # HTML layout of the dashboard
```

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
