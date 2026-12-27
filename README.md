# NeuroFocus Lab

An interactive Stroop task built with Streamlit that collects reaction time and accuracy
data as you play, then trains a small ML model to predict whether or not you're
about to make an error on the next trial.

I built this while learning classical machine learning, as a step up from the earlier ERP
simulation project (one of my other repos). The goal was to go end to end on a real ML pipeline, 
therefore to collect data, engineer features, train a model, and report honest metrics, on 
something I truly find interesting (cognitive psychology / attention).

## What a Stroop task is

You are shown a colour word (like "RED") printed in some ink colour (like blue). Your job is
to respond to the **ink color**, ignoring what the word says. When the word and ink match
(congruent) it's easy, but when they clash (incongruent) people are reliably slower and make
more mistakes. It's a classic measure of attention and cognitive control.

## What the app does

1. **Runs the task.** You click "Start / Next Trial", a colored word appears, and you press
   the button matching the ink color. The app records your reaction time and whether you
   were correct.
2. **Logs and visualizes data.** Every trial is stored in a table you can download as CSV.
   It plots recent reaction times and compares congruent vs incongruent trials.
3. **Trains a lapse predictor.** Once you've done enough trials, it builds features from
   your recent history and trains a logistic regression model to predict whether the
   current trial is an error.

## The machine learning part

The interesting bit is turning a stream of trials into something a model can learn from.
The features are built from a rolling window of the previous 5 trials:

- For each of the past 5 trials: whether it was correct, whether it was congruent, and its
  reaction time.
- A z-scored reaction time (`rt_z`) comparing the current trial's speed to a rolling
  recent average, basically "was I faster or slower than I've been lately?"
- Whether the current trial is congruent.

The target is whether the current trial is an error. The data is split keeping time order
(`shuffle=False`) so the model is tested on later trials than it trained on, which is the
honest way to evaluate something sequential. The model reports test accuracy and ROC-AUC.

## Honest caveats

This is a toy project, and I want to be upfront about its limits:

- The dataset is tiny (you generate it yourself in one sitting), therefore the model scores are
  noisy and will swing a lot between runs.
- A single person's data in one session isn't enough to train a robust predictor — the
  point here is to demonstrate the full pipeline (data -> features -> model -> metric). Not
  to claim a working lapse detector!!

What I was actually practicing was to build temporal features from sequential data, avoiding
data leakage with a time ordered split, and reading classification metrics critically.

## Running it

```bash
pip3 install -r requirements.txt
streamlit run app.py
```

(Replace `app.py` with whatever your script is named.) It opens in your browser.

## Built with

- Python
- Streamlit (the interactive app)
- scikit-learn (logistic regression)
- pandas/NumPy (data handling and features)
- matplotlib/Altair (charts)
