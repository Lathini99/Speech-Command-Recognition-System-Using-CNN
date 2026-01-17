# import necessary libraries
import os
import random
from flask import Flask, request, jsonify
from keyword_spotting_service import Keyword_Spotting_Service_Factory

# create flask app
app = Flask(__name__)

# create a route for a post request
@app.route("/predict", methods=["POST"])
def predict():
    # get audio file and save it
    audio_file = request.files["file"]
    file_name = "server/" + str(random.randint(0, 100000))
    audio_file.save(file_name)

    # invoke keyword spotting service to get the predicted keyword
    kss = Keyword_Spotting_Service_Factory()
    predicted_keyword = kss.predict(file_name)

    # remove the saved audio file
    os.remove(file_name)

    # send back the predicted keyword in json format
    data = {
        "keyword": predicted_keyword
    }
    return jsonify(data)

# run the app
if __name__ == "__main__":
    app.run(debug=True)