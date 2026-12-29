# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import numpy as np
import pandas as pd
import time
from typing import Optional, Dict, List, Tuple, Any
from distfit import distfit
from scipy import stats
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from sklearn.base import BaseEstimator, TransformerMixin
import datetime
import os
import logging


class OutlierScaler(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        distr_list: Optional[List[str]] = [
            'norm', 't', 'expon', 'pareto', 'dweibull', 
            'beta', 'gamma', 'lognorm', 
            'uniform', 'reciprocal', 'chi2', 
            'truncnorm', 'laplace', 
            'loggamma', 'loglaplace'
        ],
        lower_scale_percentiles: Optional[List[float]] = [0.05],
        lower_scale_factors: Optional[List[float]] = 0.25,
        lower_clip_percentiles: Optional[List[float]] = [0.01],
        upper_scale_percentiles: Optional[List[float]] = [0.95],
        upper_scale_factors: Optional[List[float]] = 0.25,
        upper_clip_percentiles: Optional[List[float]] = [0.99],
        method: str = 'both',
        save_plots: bool = False,
        save_path: Optional[str] = 'reports/outlier_scaler.html',
        sample_size: Optional[int] = None,
        random_state: int = None, 
        verbose: bool = True
    ):
        self.sample_size = sample_size
        self.random_state = random_state

        """
        Inicjalizuje OutlierScaler.

        Parameters:
        - distr_list (list of str, optional): 
        Lista rozkładów do przetestowania. 
        - lower_scale_percentiles (list of float, optional): 
        Lista percentyli dolnych dla skalowania. Domyślnie [0.05].
        - lower_scale_factors (list of float, optional): 
        Lista współczynników skalujących dolnych percentyli. 
        Domyślnie [None] (automatyczne obliczanie).
        - lower_clip_percentiles (list of float, optional): 
        Lista percentyli dolnych dla przycinania. Domyślnie [0.01].
        - upper_scale_percentiles (list of float, optional): 
        Lista percentyli górnych dla skalowania. Domyślnie [0.95].
        - upper_scale_factors (list of float, optional): 
        Lista współczynników skalujących górnych percentyli. 
        Domyślnie [None] (automatyczne obliczanie).
        - upper_clip_percentiles (list of float, optional): 
        Lista percentyli górnych dla przycinania. Domyślnie [0.99].
        - method (str, optional): Metoda czyszczenia 
        ('capping', 'scaling', lub 'both'). 
        - save_plots (bool): Jeśli True, generuje raport HTML 
        (tylko w metodzie fit_transform).
        - save_path (str, optional): Ścieżka zapisu wykresów HTML.
        - verbose (bool): Gdy True, wypisuje są komunikaty w konsoli.
        """
        if distr_list is None:
            self.distr_list = [
                'norm', 't', 'expon', 'pareto', 'dweibull', 
                'beta', 'gamma', 'lognorm', 'logistic', 
                'uniform', 'reciprocal', 'chi2', 
                'truncnorm', 'laplace', 'truncexpon', 
                'loggamma', 'loglaplace'
            ]
        else:
            self.distr_list = distr_list

        self.lower_scale_percentiles = (lower_scale_percentiles 
                                        if lower_scale_percentiles else [0.05])
        self.lower_scale_factors = (lower_scale_factors 
                                    if lower_scale_factors else 
                                    [None]*len(self.lower_scale_percentiles))
        self.lower_clip_percentiles = (lower_clip_percentiles 
                                       if lower_clip_percentiles else [0.01])
        self.upper_scale_percentiles = (upper_scale_percentiles 
                                        if upper_scale_percentiles else [0.95])
        self.upper_scale_factors = (upper_scale_factors 
                                    if upper_scale_factors else 
                                    [None]*len(self.upper_scale_percentiles))
        self.upper_clip_percentiles = (upper_clip_percentiles 
                                       if upper_clip_percentiles else [0.99])
        
        self.method = method
        self.save_plots = save_plots
        self._base_save_path = save_path
        self._timestamped_save_path = None
        self.verbose = verbose

        self.fitted_columns: Dict[str, Dict[str, Any]] = {}
        self.scale_factors: Dict[str, Dict[str, float]] = {}
        self.summary_list: pd.DataFrame = (
            pd.DataFrame(columns=[
                'Kolumna', 
                'Najlepszy Dopasowany Rozkład', 
                'Parametry', 
                'Score', 
                'Uwagi'
                ])
            )
        # Słownik mapujący rozkłady na ich parametry
        self.distribution_parameters: Dict[str, List[str]] = {
            'norm': [
                'loc (mean)', 'scale (standard deviation)'
                ],
            't': [
                'df (degrees of freedom)', 'loc (mean)', 'scale (scale)'
                ],
            'expon': [
                'loc (location)', 'scale (scale)'
                ],
            'pareto': [
                'b (shape)', 'loc (location)', 'scale (scale)'
                ],
            'dweibull': [
                'c (shape)', 'loc (location)', 'scale (scale)'
                ],
            'beta': [
                'a (alpha)', 'b (beta)', 'loc (location)', 'scale (scale)'
                ],
            'gamma': [
                'a (shape)', 'loc (location)', 'scale (scale)'
                ],
            'lognorm': [
                's (shape)', 'loc (location)', 'scale (scale)'
                ],
            'logistic': [
                'loc (location)', 'scale (scale)'
                ],
            'uniform': [
                'loc (minimum)', 'scale (maximum - minimum)'
                ],
            'reciprocal': [
                'a (shape)', 'loc (location)', 'scale (scale)'
                ],
            'chi2': [
                'df (degrees of freedom)', 'loc (location)', 'scale (scale)'
                ],
            'erlang': [
                'a (shape)', 'loc (location)', 'scale (scale)'
                ],
            'truncnorm': [
                'a (lower bound)', 'b (upper bound)', 
                'loc (location)', 'scale (scale)'
                ],
            'laplace': [
                'loc (location)', 'scale (scale)'
                ],
            'truncexpon': [
                'b (shape)', 'loc (location)', 'scale (scale)'
                ],
            'loggamma': [
                'a (shape)', 'loc (location)', 'scale (scale)'
                ],
            'loglaplace': [
                'loc (location)', 'scale (scale)'
                ]
        }

        self.total_fit_time = 0.0

        self._percentiles_cache = {}

        self.html_content = """
        <html>
        <head>
            <title>Raport Czyszczenia Wartości Odstających (Outliers)</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .column-section { margin-bottom: 50px; }
                .summary { margin-top: 20px; }
                .summary table { border-collapse: collapse; width: 100%; }
                .summary th, 
                .summary td { border: 1px solid #dddddd; 
                text-align: left; padding: 8px; }
                .summary th { background-color: #f2f2f2; }
                pre { background-color: #f8f8f8; padding: 10px; 
                border: 1px solid #dddddd; white-space: pre-wrap; }
                table.plot-grid { width: 100%; }
                table.plot-grid td { padding: 10px; }
                table.plot-grid img, 
                .plotly-figure { width: 100%; height: auto; }
            </style>
        </head>
        <body>
            <h1>Raport Czyszczenia Wartości Odstających (Outliers)</h1>
        """
        self.logger = logging.getLogger(__name__)
    @property
    def save_path(self):
        """
        Właściwość zwraca save_path z dołączonym timestampem.
        Dzięki temu oryginalny parametr nie jest modyfikowany,
        co umożliwia prawidłowe klonowanie obiektu.
        """
        if self._timestamped_save_path is None:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            base, ext = os.path.splitext(self._base_save_path)
            self._timestamped_save_path = f"{base}_{timestamp}{ext}"
        return self._timestamped_save_path
    
    def get_params(self, deep=True):
        # Nadpisuje get_params, by zwrócić oryginalną 
        # wartość save_path, co umożliwi poprawne klonowanie obiektu.
        params = super().get_params(deep=deep)
        params["save_path"] = self._base_save_path
        return params

    def get_feature_names_out(
            self, 
            input_features: Optional[List[str]] = None
            ) -> np.ndarray:
        """
        Zwraca oryginalne nazwy kolumn bez zmiany, 
        bez prefiksu 'outlier_scaler__'.
        """
        if input_features is None:
            return np.array(self.original_columns)
        return np.array(input_features)

    def get_parameter_names(
            self, 
            dist_name: str, 
            best_dist_params: List[float]
            ) -> List[str]:
        """
        Przypisuje nazwy parametrów dla danego rozkładu.

        Parameters:
        - dist_name (str): Nazwa rozkładu.
        - best_dist_params (list or tuple): Lista parametrów 
        rozkładu.

        Returns:
        - list of str: Lista nazw parametrów.
        """
        if dist_name in self.distribution_parameters:
            return self.distribution_parameters[dist_name]
        
        try:
            dist = getattr(stats, dist_name)
            if dist.shapes:
                shape_names = dist.shapes.replace(' ', '').split(',')
                param_names = [f'{name} (shape)' for name in shape_names]
            else:
                param_names = []
            param_names += ['loc (location)', 'scale (scale)']
        except AttributeError:
            """ 
            Jeśli rozkład nie istnieje w scipy.stats, 
            używa ogólnych nazw parametrów
            """
            param_names = ([f'param_{i+1}' for i 
                            in range(len(best_dist_params))])
        # Dopasowanie liczby nazw parametrów do liczby wartości
        if len(param_names) < len(best_dist_params):
            extra = len(best_dist_params) - len(param_names)
            param_names += [f'param_{i+1}' for i in range(extra)]
        elif len(param_names) > len(best_dist_params):
            param_names = param_names[:len(best_dist_params)]

        return param_names
    
    def _validate_and_prepare_data(
            self, 
            data: pd.DataFrame
            ) -> pd.DataFrame:
        """
        Sprawdza, czy wejście to DataFrame, 
        spisuje kolumny typu int i konwertuje je na typ float.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError(
                "Dane wejściowe muszą być typu pandas DataFrame."
                ) 
        self._original_int_cols = (
            data.select_dtypes(include=['integer'])
            .columns.tolist()
            )
        data = data.copy(deep=False)
        data[self._original_int_cols] = (
            data[self._original_int_cols]
            .astype('float64')
            )
        
        return data
    
    def _select_cols_fit(
            self, 
            data: pd.DataFrame, 
            columns: Optional[Dict[str, Dict[str, Any]]]
        ) -> Tuple[List[str], Dict]:
        """ 
        Wybiera kolumny numeryczne do analizy 
        na podstawie podanych ustawień,
        pomijając kolumny typu category.
        """
        if columns is None:
            numeric_cols = data.select_dtypes(
                include=[np.number], exclude=['category', 'object']
            ).columns.tolist()
            return numeric_cols, {}
        
        if not isinstance(columns, dict):
            raise ValueError(
                "Parametr 'columns' musi być słownikiem lub None."
            )
        
        selected_columns = []
        for col in data.select_dtypes(
            include=[np.number], exclude=['category', 'object']
            ).columns:
            if col in columns and columns[col].get('skip', False):
                if self.verbose:
                    self.logger.info(f"Kolumna '{col}' została" 
                                     " pominięta na żądanie.")
                continue
            selected_columns.append(col)

        return selected_columns, columns
    
    def _select_cols_trans(
            self, 
            data: pd.DataFrame, 
            columns: Optional[Dict[str, Dict[str, Any]]]
            ) -> Tuple[List[str], Dict]:
        """
        Wybiera kolumny numeryczne do przetwarzania, 
        pomijając typy category.
        """
        data = data.copy(deep=False)

        int_cols = data.select_dtypes(include=['integer']).columns
        data[int_cols] = data[int_cols].astype('float64')

        numeric_cols = data.select_dtypes(
            include=[np.number], exclude=['category', 'object']
        ).columns

        if columns is None:
            return list(self.fitted_columns.keys()), {}
        elif isinstance(columns, dict):
            column_settings = columns
            columns_to_process = []
            for col in numeric_cols:
                if (
                    col in column_settings 
                    and column_settings[col].get('skip', False)
                    ):
                    if self.verbose:
                        self.logger.info(f"Kolumna '{col}'" 
                                         " została pominięta na żądanie.")
                    continue
                if col in self.fitted_columns:
                    columns_to_process.append(col)
            return columns_to_process, column_settings
        else:
            raise ValueError("Parametr 'columns' ma być słownikiem lub None.")
    
    def _update_summary_with_error(self, col: str, error_msg: str) -> None:
        new_row = {
            'Kolumna': col,
            'Najlepszy Dopasowany Rozkład': None,
            'Parametry': None,
            'Score': None,
            'Uwagi': error_msg.strip()
        }
        self.summary_list = (
                pd.concat([
                    self.summary_list, 
                    pd.DataFrame([new_row])
                ], ignore_index=True)
            )
        
    def _fit_distribution_for_column(
            self, 
            col: str, 
            col_data: pd.Series, 
            col_index: int, 
            total_cols: int
            ) -> Optional[Dict[str, Any]]:
        """
        Próbuje dopasować rozkłady do danej kolumny.
        Jeśli w ustawieniach dla kolumny (self.col_settings) 
        podano klucz 'distr', użyje on wymuszonego rozkładu 
        lub listy rozkładów zamiast całej listy self.distr_list.
        W przypadku błędu aktualizuje summary_list i zwraca None.
        Mierzy również czas dopasowywania.
        """
        forced_distr = None
        if hasattr(self, 'col_settings') and self.col_settings is not None:
            if col in self.col_settings and 'distr' in self.col_settings[col]:
                forced = self.col_settings[col]['distr']
                if isinstance(forced, list):
                    forced_distr = forced
                else:
                    forced_distr = [forced]
                if self.verbose:
                    self.logger.info(f"Dla kolumny '{col}'" 
                                     f" wymuszono rozkłady: {forced_distr}")

        try:
            start_time = time.time()
            if forced_distr is not None:
                dfit_col = distfit(distr=forced_distr, verbose=0)
            else:
                dfit_col = distfit(distr=self.distr_list, verbose=0)
            results = dfit_col.fit_transform(col_data)
            elapsed_time = time.time() - start_time
            total_elapsed = time.time() - self._global_fit_start
            if self.verbose:
                self.logger.info(
                    "Distribution was fitted for the column: " 
                    f"{col} ({col_index}/{total_cols}) "
                    f"in {elapsed_time:.2f} seconds. Total fitting time " 
                    f"so far: {total_elapsed:.2f} seconds. "
                )
        except Exception as e:
            error_msg = f"Nie dopasowano rozkładów do kolumny '{col}': {e}\n"
            if self.verbose:
                self.logger.info(error_msg)
            self._update_summary_with_error(col, error_msg)
            return None

        summary = results.get('summary', pd.DataFrame())
        if summary.empty:
            msg = f"Z powodu braku danych pominięto kolumnę '{col}'.\n"
            if self.verbose:
                self.logger.info(msg)
            self._update_summary_with_error(col, msg)
            return None

        best_fit_row = summary.loc[summary['score'].idxmin()]
        return {
            'dfit_col': dfit_col,
            'summary': summary,
            'best_fit_row': best_fit_row
        }

    def _get_settings_for_column(
            self, 
            col: str, 
            col_settings: Dict
            ) -> Dict[str, Any]:
        """
        Zwraca ustawienia dla danej kolumny – jeżeli użytkownik 
        podał specyficzne opcje, wykorzystuje je; w przeciwnym 
        razie zwraca wartości domyślne.
        """
        if col_settings is not None and col in col_settings:
            settings = col_settings[col]
            lower_scale = settings.get(
                'lower_scale_percentiles', self.lower_scale_percentiles)
            upper_scale = settings.get(
                'upper_scale_percentiles', self.upper_scale_percentiles)
            lower_clip = settings.get(
                'lower_clip_percentiles', self.lower_clip_percentiles)
            upper_clip = settings.get(
                'upper_clip_percentiles', self.upper_clip_percentiles)
            lower_scale_factors = settings.get(
                'lower_scale_factors', [None]*len(lower_scale))
            upper_scale_factors = settings.get(
                'upper_scale_factors', [None]*len(upper_scale))
        else:
            lower_scale = self.lower_scale_percentiles
            upper_scale = self.upper_scale_percentiles
            lower_clip = self.lower_clip_percentiles
            upper_clip = self.upper_clip_percentiles
            lower_scale_factors = (
                self.lower_scale_factors 
                if len(self.lower_scale_factors) == len(lower_scale) 
                else [None]*len(lower_scale)
                )
            upper_scale_factors = (
                self.upper_scale_factors 
                if len(self.upper_scale_factors) == len(upper_scale) 
                else [None]*len(upper_scale)
                )
        return {
            'lower_scale_percentiles': lower_scale,
            'upper_scale_percentiles': upper_scale,
            'lower_clip_percentiles': lower_clip,
            'upper_clip_percentiles': upper_clip,
            'lower_scale_factors': lower_scale_factors,
            'upper_scale_factors': upper_scale_factors
        }

    def _compute_percentiles_for_column(
            self, 
            col: str, 
            best_dist, 
            best_dist_params: Tuple,
            lower_scale: List[float], 
            upper_scale: List[float],
            lower_clip: List[float], 
            upper_clip: List[float]
        ) -> Tuple[Dict[str, float], str]:
        """
        Oblicza percentyle dla skalowania i przycinania 
        dla danej kolumny. Wykorzystuje wektorowe obliczenia 
        dla grup percentyli. Zwraca słownik percentyli 
        oraz raport tekstowy.
        """
        percentiles_values = {}
        column_report = f"Kolumna: {col}\n"

        # Bezpieczne pobranie nazwy rozkładu
        try:
            dist_name = best_dist.__name__
        except AttributeError:
            try:
                dist_name = best_dist.name
            except AttributeError:
                dist_name = str(best_dist)

        def compute_group(
                percentiles_list: List[float], 
                group_name: str
                ) -> None:
            nonlocal column_report, percentiles_values
            try:
                # Wywołanie wektorowe, best_dist.ppf akceptuje tablicę
                results = best_dist.ppf(percentiles_list, *best_dist_params)
                # Upewnia się, że wyniki są w postaci numpy array
                results = np.atleast_1d(results)
            except Exception:
                # W przypadku błędu wykonuje iterację
                results = []
                for p in percentiles_list:
                    try:
                        results.append(best_dist.ppf(p, *best_dist_params))
                    except Exception:
                        results.append(np.nan)
            for i, p in enumerate(percentiles_list):
                key = f"{group_name}_{int(p*100)}"
                val = results[i] if i < len(results) else np.nan
                percentiles_values[key] = val
                label = "dolny" if "lower" in group_name else "górny"
                desc = "skalowania" if "scale" in group_name else "przycinania"
                column_report += (
                    f"{int(p*100)}-ty percentyl {label} " 
                    f"dla {desc} ({dist_name}): {val}\n"
                    )

        # Obliczenie percentyli dla każdej grupy
        compute_group(lower_scale, "lower_scale")
        compute_group(upper_scale, "upper_scale")
        compute_group(lower_clip, "lower_clip")
        compute_group(upper_clip, "upper_clip")

        return percentiles_values, column_report

    def _compute_scaling_factors_for_column(
            self, col_data: pd.Series,
            lower_scale: List[float], 
            upper_scale: List[float],
            lower_scale_factors: List[Any], 
            upper_scale_factors: List[Any],
            percentiles_values: Dict[str, float]
        ) -> Tuple[Dict[str, float], str]:
        """
        Oblicza współczynniki skalujące dla dolnych i górnych 
        percentyli. Zwraca słownik współczynników oraz raport 
        tekstowy.
        """
        scaling_report = ""
        scale_factors_column = {}

        for idx, p in enumerate(lower_scale):
            key = f'lower_scale_{int(p*100)}'
            empirical_percentile = np.percentile(col_data, p*100)
            theoretical_percentile = percentiles_values.get(key, np.nan)
            user_scale_factor = (
                lower_scale_factors[idx] 
                if lower_scale_factors and idx < len(lower_scale_factors) 
                else None
                )
            if user_scale_factor is not None:
                scale_factors_column[key] = user_scale_factor
                scaling_report += (
                    f"Użyto własnego czynnika skalującego dla " 
                    f"{int(p*100)}% dolnego percentyla: {user_scale_factor}\n"
                    )
            elif not (np.isnan(theoretical_percentile) 
                      or empirical_percentile == 0):
                scale_factor = theoretical_percentile / empirical_percentile
                scale_factors_column[key] = scale_factor
                scaling_report += (
                    f"Czynnik skalujący dla {int(p*100)}% dolnego " 
                    f"percentyla: {scale_factor}\n"
                    )
            else:
                scale_factors_column[key] = np.nan
                scaling_report += (
                    f"Nie można obliczyć czynnika skalującego " 
                    f"dla {int(p*100)}% dolnego percentyla.\n"
                    )

        for idx, p in enumerate(upper_scale):
            key = f'upper_scale_{int(p*100)}'
            empirical_percentile = np.percentile(col_data, p*100)
            theoretical_percentile = percentiles_values.get(key, np.nan)
            user_scale_factor = (
                upper_scale_factors[idx] 
                if upper_scale_factors and idx < len(upper_scale_factors) 
                else None
                )
            if user_scale_factor is not None:
                scale_factors_column[key] = user_scale_factor
                scaling_report += (
                    f"Użyto własnego czynnika skalującego dla {int(p*100)}% " 
                    f"górnego percentyla: {user_scale_factor}\n"
                    )
            elif not (np.isnan(theoretical_percentile) 
                      or empirical_percentile == 0):
                scale_factor = theoretical_percentile / empirical_percentile
                scale_factors_column[key] = scale_factor
                scaling_report += (
                    f"Czynnik skalujący dla {int(p*100)}% górnego " 
                    f"percentyla: {scale_factor}\n"
                    )
            else:
                scale_factors_column[key] = np.nan
                scaling_report += (
                    f"Nie można obliczyć czynnika skalującego " 
                    f"dla {int(p*100)}% górnego percentyla.\n"
                    )

        return scale_factors_column, scaling_report

    def _update_summary(
            self, 
            col: str, 
            best_dist_name: str, 
            param_names: List[str], 
            best_dist_params: List[float], 
            score: float, 
            uwagi: Optional[str]
            ):
        new_row = {
            'Kolumna': col,
            'Najlepszy Dopasowany Rozkład': best_dist_name,
            'Parametry': ', '.join(
                [f"{desc}: {val}" for desc, val in 
                 zip(param_names, best_dist_params)]
                 ),
            'Score': score,
            'Uwagi': uwagi.strip() if uwagi else None
        }
        self.summary_list = (
            pd.concat([
                self.summary_list, 
                pd.DataFrame([new_row])
                ], ignore_index=True)
            )

    def fit(self, 
            X: pd.DataFrame, 
            y=None, 
            columns: Optional[Dict[str, Dict[str, Any]]] = None
            ) -> 'OutlierScaler':
        """
        Dopasowuje rozkłady do danych i zapisuje 
        wyniki w strukturach klasy.
        """
        if self.verbose:
            self.logger.info("Dopasowanie transformera OutlierScaler.") 
        if self.sample_size is not None and self.sample_size < len(X):
            if self.verbose:
                self.logger.info(f"Losowanie próbki {self.sample_size}" 
                                 " wierszy z danych.")
            X = X.sample(n=self.sample_size, random_state=self.random_state)

        X = self._validate_and_prepare_data(X)
        cols_to_process, col_settings = self._select_cols_fit(X, columns)
        self.col_settings = col_settings
        
        total_cols = len(cols_to_process)

        self._global_fit_start = time.time()

        def process_column_in_parallel(col, col_index):
            """
            Funkcja do przetwarzania kolumn w tle, 
            obejmująca dopasowanie rozkładu.
            """
            col_data = X[col].dropna()
            fit_results = self._fit_distribution_for_column(
                col, col_data, col_index, total_cols
                )
            if fit_results is None:
                return None

            best_fit_row = fit_results['best_fit_row']
            best_dist_name = best_fit_row['name']
            best_dist_params = best_fit_row['params']
            param_names = self.get_parameter_names(
                best_dist_name, best_dist_params
                )
            # Próba uzyskania obiektu rozkładu z scipy.stats
            try:
                best_dist = getattr(stats, best_dist_name)
            except AttributeError:
                error_msg = (
                    f"Rozkład '{best_dist_name}' nie istnieje "
                    f"w scipy.stats. Nie można obliczyć percentyli.\n"
                )
                if self.verbose:
                    self.logger.info(error_msg)
                self._update_summary(col, best_dist_name, param_names, 
                                    best_dist_params, best_fit_row['score'], 
                                    error_msg)
                return None

            # Obliczenie percentyli i raportu
            settings = self._get_settings_for_column(col, col_settings)
            lower_scale = settings['lower_scale_percentiles']
            upper_scale = settings['upper_scale_percentiles']
            lower_clip = settings['lower_clip_percentiles']
            upper_clip = settings['upper_clip_percentiles']
            lower_scale_factors = settings['lower_scale_factors']
            upper_scale_factors = settings['upper_scale_factors']

            percentiles_values, column_report = (
                self._compute_percentiles_for_column(
                    col, best_dist, best_dist_params, 
                    lower_scale, upper_scale, 
                    lower_clip, upper_clip
                )
            )
            scale_factors_column, scaling_report = (
                self._compute_scaling_factors_for_column(
                    col_data, lower_scale, upper_scale, lower_scale_factors, 
                    upper_scale_factors, percentiles_values
                )
            )
            column_report += scaling_report

            self.scale_factors[col] = scale_factors_column

            self.fitted_columns[col] = {
                'distribution': best_dist_name,
                'parameters': best_dist_params,
                'score': best_fit_row['score'],
                'distfit_instance': fit_results['dfit_col'],
                'percentiles': percentiles_values
            }

            self._update_summary(col, best_dist_name, 
                                 param_names, best_dist_params, 
                                 best_fit_row['score'], None)

            self.original_columns = X.columns.tolist()
            return self

        with ThreadPoolExecutor() as executor:
            for col_index, col in enumerate(cols_to_process):
                executor.submit(process_column_in_parallel, col, col_index + 1) 
    
    def _restore_integer_types(
            self, 
            cleaned_data: pd.DataFrame
            ) -> pd.DataFrame:
        """
        Przywraca typy całkowite (int) dla kolumn, 
        które pierwotnie miały typ int,
        ignorując kolumny, które nie są liczbowe.
        """
        if not hasattr(self, '_original_int_cols'):
            return cleaned_data

        for col in self._original_int_cols:
            if (
                col in cleaned_data.columns 
                and pd.api.types.is_numeric_dtype(cleaned_data[col])
            ):
                if pd.api.types.is_float_dtype(cleaned_data[col]):
                    cleaned_data[col] = (cleaned_data[col].round()
                                         .astype('int64'))

        return cleaned_data
    
    def _apply_scaling(
            self, 
            col: str, 
            col_data: pd.Series, 
            transformed_col: pd.Series,
            percentiles_values: Dict[str, float],
            scale_factors_col: Dict[str, float]
            ) -> Tuple[pd.Series, str]:
        """
        Skalowanie wartości odstających – przekształca 
        dane, gdy metoda to 'scaling' lub 'both'.
        """
        scaling_report = ""
        if self.method in ['scaling', 'both']:
            for p_key, p_val in percentiles_values.items():
                if p_key.startswith('upper_scale') and not np.isnan(p_val):
                    scale_factor = scale_factors_col.get(p_key, 1.0)
                    mask = transformed_col > p_val
                    transformed_col.loc[mask] = (
                        p_val + (transformed_col.loc[mask] - p_val) 
                        * scale_factor
                        )
                    scaling_report += (
                        f"Outliers powyżej {p_key.split('_')[2]}% zostały "
                        f"skalowane z współczynnikiem {scale_factor:.4f}.\n"
                        )
                elif p_key.startswith('lower_scale') and not np.isnan(p_val):
                    scale_factor = scale_factors_col.get(p_key, 1.0)
                    mask = transformed_col < p_val
                    transformed_col.loc[mask] = (
                        p_val + (transformed_col.loc[mask] - p_val) 
                        * scale_factor
                        )
                    scaling_report += (
                        f"Outliers poniżej {p_key.split('_')[2]}% zostały "
                        f"skalowane z współczynnikiem {scale_factor:.4f}.\n"
                        )
        return transformed_col, scaling_report

    def _apply_capping(
            self, 
            col: str, 
            col_data: pd.Series, 
            transformed_col: pd.Series,
            percentiles_values: Dict[str, float]
            ) -> Tuple[pd.Series, str]:
        """
        Przycinanie wartości odstających – ustala 
        granice na podstawie obliczonych percentyli.
        """
        capping_report = ""
        if self.method in ['capping', 'both']:
            for p_key, p_val in percentiles_values.items():
                if p_key.startswith('upper_clip') and not np.isnan(p_val):
                    mask = transformed_col > p_val
                    transformed_col.loc[mask] = p_val
                    capping_report += (
                        f"Outliers powyżej {p_key.split('_')[2]}% " 
                        f"zostały przycięte do {p_val}.\n"
                        )
                elif p_key.startswith('lower_clip') and not np.isnan(p_val):
                    mask = transformed_col < p_val
                    transformed_col.loc[mask] = p_val
                    capping_report += (
                        f"Outliers poniżej {p_key.split('_')[2]}% " 
                        f"zostały przycięte do {p_val}.\n"
                        )
        return transformed_col, capping_report

    def _generate_plots(
            self, 
            col: str, 
            col_data: pd.Series, 
            transformed_col: pd.Series,
            percentiles_values: Dict[str, float], 
            dfit_col, 
            best_dist_name: str,
            params_with_names_full_str: str, 
            column_report: str
            ) -> Tuple[str, str]:
        """
        Generuje wykresy (zarówno Plotly, jak i matplotlib) 
        oraz buduje HTML-owy raport dla przetwarzanej kolumny.
        Logika raportowania pozostaje zgodna z wersją oryginalną.
        """
        import plotly.express as px
        import plotly.io as pio
        import matplotlib.pyplot as plt
        import base64

        plot_html = ""
        if self.save_plots:
            # Przygotowanie danych do wykresu
            plot_df = pd.DataFrame({
                'Oczyszczone': transformed_col,
                'Oryginalne': col_data
            })
            plot_df_melted = (
                plot_df.melt(var_name='Typ Danych', value_name=col)
                )

            # Wykres interaktywny z Plotly
            fig = px.histogram(
                plot_df_melted,
                x=col,
                color='Typ Danych',
                nbins=50,
                histnorm='percent',
                opacity=0.75,
                barmode='overlay',
                title=f'Histogram po czyszczeniu outlierów w {col}',
                labels={'value': col, 'Typ Danych': 'Typ Danych'},
                color_discrete_sequence=['orange', 'skyblue']
            )

            # Dodanie linii oznaczających percentyle
            for p_key, val in percentiles_values.items():
                if not np.isnan(val):
                    percentage = p_key.split('_')[2]
                    fig.add_vline(
                        x=val,
                        line=dict(color='red', dash='dash'),
                        annotation=dict(
                            text=f'{percentage}%',
                            showarrow=True,
                            arrowhead=1,
                            ax=20,
                            ay=-40,
                            font=dict(color='red'),
                            bgcolor='white'
                        )
                    )

            # Dodanie informacji o rozkładzie
            dist_info = f"Rozkład: {best_dist_name}"
            fig.add_annotation(
                x=0.95, y=0.95, xref="paper", yref="paper",
                text=dist_info,
                showarrow=False,
                font=dict(size=12, color="black"),
                align="right",
                bgcolor="rgba(255, 255, 255, 0.8)",
                bordercolor="black",
                borderwidth=1
            )

            # Konwersja wykresu Plotly do HTML
            if self.save_plots:
                fig_html = (
                    pio.to_html(fig, include_plotlyjs='cdn', full_html=False)
                    )
            else:
                fig_html = ""

            # Dodatkowe wykresy przy użyciu matplotlib
            if self.save_plots:
                # 1. Plot Summary
                with plt.ioff():
                    dfit_col.plot_summary(
                        n_top=10, 
                        title="Top 10 distributions describing the column"
                        )
                    buf1 = BytesIO()
                    plt.savefig(buf1, format='png', bbox_inches='tight')
                    plt.close()
                buf1.seek(0)
                img1_base64 = base64.b64encode(buf1.read()).decode('utf-8')
                img1_html = (
                    f'<img src="data:image/png;base64,' 
                    f'{img1_base64}" alt="Plot Summary" />'
                    )

                # 2. Plot dopasowania rozkładu
                with plt.ioff():
                    dfit_col.plot()
                    plt.title(
                        f'Wykres dopasowanego rozkładu teoretycznego ' 
                        f'przed transformacją kolumny {col}', fontsize=14
                        )
                    buf2 = BytesIO()
                    plt.savefig(buf2, format='png', bbox_inches='tight')
                    plt.close()
                buf2.seek(0)
                img2_base64 = base64.b64encode(buf2.read()).decode('utf-8')
                img2_html = (
                    f'<img src="data:image/png;base64,' 
                    f'{img2_base64}" alt="Plot" />'
                    )

                # 3. QQ Plot
                with plt.ioff():
                    dfit_col.qqplot(col_data)
                    plt.title(
                        f'QQ Plot danych przed transformacją ' 
                        f'kolumny {col}', fontsize=14
                        )
                    buf3 = BytesIO()
                    plt.savefig(buf3, format='png', bbox_inches='tight')
                    plt.close()
                buf3.seek(0)
                img3_base64 = base64.b64encode(buf3.read()).decode('utf-8')
                img3_html = (
                    f'<img src="data:image/png;base64,' 
                    f'{img3_base64}" alt="QQ Plot" />'
                    )

                # Ułożenie wykresów w siatkę 2x2
                grid_html = f"""
                <table class="plot-grid">
                    <tr>
                        <td>{fig_html}</td>
                        <td>{img1_html}</td>
                    </tr>
                    <tr>
                        <td>{img2_html}</td>
                        <td>{img3_html}</td>
                    </tr>
                </table>
                """
            else:
                grid_html = f"""
                <div class="plotly-figure">
                    {fig_html}
                </div>
                """

            # Budowa HTML-owego raportu dla kolumny
            if self.save_plots:
                summary_html = f"""
                <div class="column-section">
                    <h3>Kolumna: {col}</h3>
                    {grid_html}
                    <div class="summary">
                        <h3>Podsumowanie</h3>
                        <table>
                            <tr>
                                <th>Najlepszy Dopasowany Rozkład</th>
                                <td>{best_dist_name}</td>
                            </tr>
                            <tr>
                                <th>Parametry</th>
                                <td>{params_with_names_full_str}</td>
                            </tr>
                            <tr>
                                <th>Score</th>
                                <td>{self.fitted_columns[col]['score']}</td>
                            </tr>
                        </table>
                    </div>
                    <div class="detailed-report">
                        <h3>Przetwarzanie kolumny</h3>
                        <pre>{column_report}</pre>
                    </div>
                </div>
                <hr>
                """
            else:
                summary_html = f"""
                <div class="column-section">
                    <h3>Kolumna: {col}</h3>
                    {grid_html}
                    <div class="summary">
                        <h3>Podsumowanie</h3>
                        <table>
                            <tr>
                                <th>Najlepszy Dopasowany Rozkład</th>
                                <td>{best_dist_name}</td>
                            </tr>
                            <tr>
                                <th>Parametry</th>
                                <td>{params_with_names_full_str}</td>
                            </tr>
                            <tr>
                                <th>Score</th>
                                <td>{self.fitted_columns[col]['score']}</td>
                            </tr>
                        </table>
                    </div>
                    <div class="detailed-report">
                        <h3>Przetwarzanie kolumny</h3>
                        <pre>{column_report}</pre>
                    </div>
                </div>
                <hr>
                """
            plot_html = summary_html
            return plot_html, column_report
        else:
            return "", column_report
        

    def transform(
            self, 
            data: pd.DataFrame, 
            columns: Optional[Dict[str, Dict[str, Any]]] = None
            ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise ValueError(
                "Dane wejściowe muszą być typu pandas DataFrame."
                )

        numeric_cols = data.select_dtypes(include=[np.number]).columns
        cols_to_process = [col for col in self.fitted_columns 
                           if col in numeric_cols]

        if not cols_to_process:
            raise ValueError(
                "Brak kolumn numerycznych do przetworzenia. Sprawdź, czy "
                "`fit` zostało wykonane poprawnie i typy kolumn wejściowych."
            )

        if self.verbose:
            self.logger.info("Rozpoczęcie transformacji danych...")

        cleaned_data = data.copy()

        def process_column(col):
            column_report = f"Kolumna: {col}\n"
            if col not in self.fitted_columns:
                if self.verbose:
                    self.logger.info(f"Kolumna '{col}' nie została dopasowana." 
                                     " Pomijanie.")
                return None, None
            
            best_dist_name = self.fitted_columns[col]['distribution']
            dfit_col = self.fitted_columns[col]['distfit_instance']
            percentiles_values = self.fitted_columns[col]['percentiles']
            scale_factors_col = self.scale_factors.get(col, {})

            col_data = data[col].dropna()
            transformed_col = col_data.copy(deep=False)

            transformed_col, scaling_report = self._apply_scaling(
                col, col_data, transformed_col,
                percentiles_values, scale_factors_col
            )
            column_report += scaling_report

            transformed_col, capping_report = self._apply_capping(
                col, col_data, transformed_col, percentiles_values
            )
            column_report += capping_report

            """
            Zwrócenie przetworzonej kolumny i raportu 
            bez generowania wykresów
            """
            return (transformed_col, column_report, 
                    best_dist_name, dfit_col, 
                    percentiles_values)

        with ThreadPoolExecutor() as executor:
            results = list(executor.map(process_column, cols_to_process))

        total_cols = len(cols_to_process)

        for idx, col in enumerate(cols_to_process):
            if results[idx] is not None:
                (transformed_col, column_report, best_dist_name, 
                 dfit_col, percentiles_values) = results[idx]
                cleaned_data.loc[data[col].dropna().index, 
                                 col] = transformed_col
                # Generowanie raportu HTML po zakończeniu przetwarzania
                params_with_names_full_str = self.summary_list.loc[
                    self.summary_list['Kolumna'] == col, 'Parametry'
                ].values[0] if (len(self.summary_list.loc[
                    self.summary_list['Kolumna'] == col, 'Parametry'
                    ]) > 0) else "Brak danych"

                plot_html, column_report = self._generate_plots(
                    col, data[col], transformed_col, 
                    percentiles_values, dfit_col, best_dist_name,
                    params_with_names_full_str, column_report
                )
                self.html_content += plot_html

                if self.verbose:
                    self.logger.info(
                        "Starting transformation for the " 
                        f"column: {col} ({idx+1}/{total_cols}) "
                    )

        cleaned_data = self._restore_integer_types(cleaned_data)
        return cleaned_data

    def _finalize_report(self) -> None:
        """
        Finalizuje raport HTML: zamyka strukturę HTML, zapisuje 
        plik (jeśli ustawiono save_plots) i resetuje zawartość 
        html_content do domyślnego nagłówka.
        """
        self.html_content += "\n</body>\n</html>\n"

    def fit_transform(
            self, 
            X: pd.DataFrame, 
            y=None, 
            columns: Optional[Dict[str, Dict[str, Any]]] = None
            ) -> pd.DataFrame:
        """
        Kombinacja metod fit i transform: 
        dopasowuje rozkłady do danych i stosuje przekształcenia.

        Parameters:
        - data (pd.DataFrame): DataFrame zawierający dane.
        - columns (dict of str to dict, optional): Słownik 
        z ustawieniami dla kolumn.
        Jeśli `columns=None`, przetwarza kolumny numeryczne 
        z domyślnymi ustawieniami.

        Returns:
        - cleaned_data (pd.DataFrame): DataFrame 
        z przekształconymi danymi.
        - summary_df (pd.DataFrame): DataFrame zawierający 
        najlepszy rozkład i parametry dla każdej kolumny.
        """
        self.fit(X, y, columns)
        cleaned_data = self.transform(X, columns)
        self._finalize_report()
        if self.save_plots and self.save_path is not None:
            os.makedirs("reports", exist_ok=True)
            with open(self.save_path, 'w', encoding='utf-8') as f:
                f.write(self.html_content)
            if self.verbose:
                self.logger.info("Raport HTML został zapisany" 
                                 f" do pliku '{self.save_path}'.")
            if self.verbose:
                self.logger.info("\n")
        return cleaned_data
    

 # Przykłady użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from data_classes.scaler import OutlierScaler

    np.random.seed(42)
    
    # Generowanie przykładowych danych: 
    data = pd.DataFrame({
        "feature1": np.random.normal(loc=100, scale=15, size=10000),
        "feature2": np.random.normal(loc=50, scale=5, size=10000),
        "col_to_skip": np.random.normal(loc=50, scale=5, size=10000)
    })
    outlier_values = np.array([100, 110, 120, 130, 140])
    data.loc[data.sample(len(outlier_values), 
                         random_state=42).index, "feature2"] = outlier_values

    print("Statystyki przed czyszczeniem outlierów:")
    print(data.describe())

    # Opcjonalne specyficzne definicje dla kolumn
    scl_columns_settings = {
        'feature2': {
            'distr': ['norm', 'expon'],
            'lower_scale_percentiles': [0.30],
            'upper_scale_percentiles': [0.95],
            'lower_clip_percentiles': [0.01],
            'upper_clip_percentiles': [0.70],
            'lower_scale_factors': [0.4],      
            'upper_scale_factors': [0.4]      
            },
            'col_to_skip': {'skip': True}
        }

    # Opcjonalna lista rozkładów do analizy
    list_scl_distr = [
        'norm', 't', 'expon', 'pareto', 'dweibull', 'beta', 'gamma',
        'lognorm', 'logistic', 'uniform', 'reciprocal', 'chi2',
        'erlang', 'truncnorm', 'laplace', 'truncexpon',
        'loggamma', 'loglaplace']

    # Inicjalizacja OutlierScaler
    scaler = (
        OutlierScaler(
            distr_list=list_scl_distr,
            lower_scale_percentiles=[0.05],
            lower_scale_factors=[0.4],
            lower_clip_percentiles=[0.01],
            upper_scale_percentiles=[0.95],
            upper_scale_factors=[0.4],
            upper_clip_percentiles=[0.99],
            method="both",
            save_plots=False,
            sample_size=None, 
            verbose=True
            )
        )

    # Dopasowanie transformera i przekształcenie danych
    cleaned_data = scaler.fit_transform(data, columns=scl_columns_settings)

    print("\nStatystyki po czyszczeniu outlierów:")
    print(cleaned_data.describe())
    print("\nSPodsumowanie wyników:")
    print(scaler.summary_list)
