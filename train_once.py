import pandas as pd        # for reading CSV files
from flask import Flask

from app import MODEL_JSON
from fortuna_model import fortuna_train

MODEL_JSON = "model_fortuna.json"

def main():

    dataframe = pd.read_csv("training_data.csv")


    X = dataframe[["k1", "k2", "step_m"]].values                # Features
    y = dataframe["dist_m"].values                              # Actual distance


    # Creates and object model of the FortunaModel class, and a variable best_loss
        # best_loss is calculate by calling the mse function from the fortune_train
    model, best_loss = fortuna_train(X, y)


    model.save(MODEL_JSON)                                      # Saves the trained model as a json file

    print(f"Saved {MODEL_JSON}, best MSE = {best_loss:.3f}")

main()