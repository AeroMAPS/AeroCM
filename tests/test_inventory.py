import unittest

import numpy as np
import pandas as pd

from aerocm.climate_models.ipcc_climate_model import IPCCClimateModel


class TestInventory(unittest.TestCase):
    def model(self, inventory):
        return IPCCClimateModel(2020, 2022, "CO2", inventory, {"ratio_erf_rf": 1.0}, {})

    def test_year_indexed_series_matches_array(self):
        emissions = pd.Series([1.0, 0.0, 2.0], index=[2020, 2021, 2022])
        expected = self.model(emissions.to_numpy()).run()
        actual = self.model(emissions).run()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

    def test_series_uses_row_order(self):
        emissions = pd.Series([1.0, 0.0, 2.0], index=[2, 0, 1])
        np.testing.assert_array_equal(
            self.model(emissions).specie_inventory, emissions.to_numpy()
        )
        self.assertIsInstance(self.model(emissions).specie_inventory, np.ndarray)

    def test_wrong_length_series(self):
        with self.assertRaisesRegex(ValueError, "Inventory length must be 3"):
            self.model(pd.Series([1.0, 2.0]))
