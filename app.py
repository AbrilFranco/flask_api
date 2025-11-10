from flask import Flask, render_template

app = Flask(__name__)

@app.route('/')
def index():
    # Datos simulados del modelo
    results = {
        "f1_score": 0.9281,
        "accuracy": 0.9295
    }
    return render_template("index.html", results=results)

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)

