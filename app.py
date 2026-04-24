import subprocess
import os
from flask import Flask, render_template, jsonify, send_from_directory

app = Flask(__name__)

# Root directory of the project
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/play', methods=['POST'])
def play_game():
    try:
        # Launch play.py in a separate process
        # Using sys.executable to ensure we use the same python environment
        import sys
        subprocess.Popen([sys.executable, 'play.py'], cwd=PROJECT_ROOT)
        return jsonify({"status": "success", "message": "Game started!"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(os.path.join(PROJECT_ROOT, 'static'), filename)

@app.route('/media/<path:filename>')
def serve_media(filename):
    return send_from_directory(PROJECT_ROOT, filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
