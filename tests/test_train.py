import unittest
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train import prepare, pipeline, NUM, CAT

class Tests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([{**{c: i for c in NUM}, **{c: "a" if i%2 else "b" for c in CAT},
                              "customerID": str(i), "Churn": "Yes" if i%2 else "No"} for i in range(10)])
    def test_prepare(self):
        df = self.fixture()
        df["TotalCharges"] = df["TotalCharges"].astype(str)
        df.loc[0,"TotalCharges"] = " "
        x,y = prepare(df)
        self.assertTrue(pd.isna(x.loc[0,"TotalCharges"]))
        self.assertNotIn("customerID",x)
        self.assertNotIn("Churn",x)
        self.assertEqual(y.sum(),5)
    def test_duplicate(self):
        df = self.fixture()
        df.loc[1,"customerID"] = df.loc[0,"customerID"]
        with self.assertRaises(ValueError):
            prepare(df)
    def test_unseen_category(self):
        x,y = prepare(self.fixture())
        model = pipeline(LogisticRegression()).fit(x,y)
        x.loc[0,"Contract"] = "unseen"
        self.assertEqual(model.predict_proba(x).shape,(10,2))
