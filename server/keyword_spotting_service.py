# import the necessary packages
import tensorflow as tf
import numpy as np
import librosa

SAVE_MODEL_PATH = "model.h5"
SAMPLES_TO_CONSIDER = 22050  # 1 sec

class Keyword_Spotting_Service:
    model = None
    _mapping = ['bed' ,'bird' ,'cat' ,'dog' ,'down', 'eight', 'five' ,'four', 'go', 'happy',
 'house' ,'left', 'marvin', 'nine' ,'no', 'off' ,'on' ,'one', 'right', 'seven',
 'sheila' ,'six' ,'stop', 'three' ,'tree', 'two', 'up' ,'wow', 'yes', 'zero']
    _instance = None

    def predict(self, file_path):
        # extract MFCC
        MFCCs = self.preprocess(file_path)

        # make prediction
        MFCCs = MFCCs[np.newaxis, ..., np.newaxis]
        predictions = self.model.predict(MFCCs)
        predicted_keyword = self._mapping[np.argmax(predictions)]

        return predicted_keyword

    def preprocess(self, file_path, num_mfcc=13, n_fft=2048, hop_length=512):
        # load audio file
        signal, sr = librosa.load(file_path)

        # ensure consistency in the audio file length
        if len(signal) >= SAMPLES_TO_CONSIDER:
            signal = signal[:SAMPLES_TO_CONSIDER]

        # extract MFCCs
        MFCCs = librosa.feature.mfcc(y= signal,sr=sr, n_mfcc=num_mfcc, n_fft=n_fft,
            hop_length=hop_length)
        return MFCCs.T
    
def Keyword_Spotting_Service_Factory():
    # ensure an instance is created only the first time the factory function is called
    if Keyword_Spotting_Service._instance is None:
        Keyword_Spotting_Service._instance = Keyword_Spotting_Service()
        Keyword_Spotting_Service.model = tf.keras.models.load_model(SAVE_MODEL_PATH)
    return Keyword_Spotting_Service._instance