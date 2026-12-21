"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Sammlung allgemeiner Hilfsfunktionen (Sortierschlüssel, Aggregation von Dictionaries, Rundungs- und String-Hilfen).
"""

# Bibliotheken einladen

# Standard Bibliotheken
import time
import pickle
import numpy as np
from pathlib import Path


def domain_sort_key(x):
    """
    Erzeugt einen Sortierschlüssel für Domain-Namen.

    Parameter:
    - x (str): Domain-Name, für den der Sortierschlüssel erzeugt werden soll.

    Rückgabe:
    - tuple: Tupel der Form (0, float(x)) für numerische Strings bzw. (1, x.lower()) sonst, das
      direkt als key-Argument für sorted() verwendet werden kann.
    """

    try:
        return (0, float(x))
    except ValueError:
        return (1, x.lower())


def combine_dics(listOfDics):
    """
    Kombiniert mehrere Dictionaries mit identischen Schlüsseln zu einem einzigen Dictionary.

    Parameter:
    - listOfDics (list[dict]): Liste mehrerer Dictionaries, deren Werte entweder Listen oder einzelne
      numerische Werte (int, float, complex bzw. die entsprechenden numpy-Typen) sind.

    Rückgabe:
    - finalCombinedDic (dict): Zusammengeführtes Dictionary, in dem die Werte aller Eingabe-Dictionaries
      pro Schlüssel zusammengefasst sind.
    """

    finalCombinedDic = {}
    for mydict in listOfDics:
        for mylist in mydict:
            if type(mydict[mylist]) == list: # Wenn in den Dictionaries Listen sind
                if mylist in finalCombinedDic:
                    finalCombinedDic[mylist] = finalCombinedDic[mylist] + (mydict[mylist])
                else:
                    finalCombinedDic[mylist] = mydict[mylist]
            elif isinstance(mydict[mylist], (int, float, complex, np.integer, np.floating, np.complexfloating)):
                if mylist in finalCombinedDic:
                    finalCombinedDic[mylist] = finalCombinedDic[mylist] + [mydict[mylist]]
                else:
                    finalCombinedDic[mylist] = [mydict[mylist]]
            else:
                raise Exception("Dieser Fall des Datentyps in den Dictionaries wird noch nicht abgedeckt. Bitte Code noch anpassen") 

    return finalCombinedDic


def calculate_mean(mydict):
    """
    Berechnet für jeden Schlüssel eines Dictionaries den Mittelwert des zugehörigen Werte-Vektors.

    Parameter:
    - mydict (dict): Dictionary, dessen Werte iterierbare numerische Container (Liste, Array) sind.

    Rückgabe:
    - meanDict (dict): Dictionary mit denselben Schlüsseln wie mydict und dem jeweiligen Mittelwert
      als Wert.
    """

    meanDict = {}
    for mylist in mydict:
        meanDict[mylist] = np.mean(mydict[mylist])

    return meanDict


def calculate_median(mydict):
    """
    Berechnet für jeden Schlüssel eines Dictionaries den Median des zugehörigen Werte-Vektors.

    Parameter:
    - mydict (dict): Dictionary, dessen Werte iterierbare numerische Container (Liste, Array) sind.

    Rückgabe:
    - meanDict (dict): Dictionary mit denselben Schlüsseln wie mydict und dem jeweiligen Median als
      Wert.
    """

    meanDict = {}
    for mylist in mydict:
        meanDict[mylist] = np.median(mydict[mylist])

    return meanDict

def calculateStd(mydict):
    """
    Berechnet für jeden Schlüssel eines Dictionaries die Standardabweichung des zugehörigen Werte-Vektors.

    Parameter:
    - mydict (dict): Dictionary, dessen Werte iterierbare numerische Container (Liste, Array) sind.

    Rückgabe:
    - stdDict (dict): Dictionary mit denselben Schlüsseln wie mydict und der jeweiligen
      Standardabweichung als Wert.
    """

    stdDict = {}
    for mylist in mydict:
        stdDict[mylist] = np.std(mydict[mylist])

    return stdDict

def round_to_significant_figures(num, sigFigs):
    """
    Rundet eine Zahl auf eine vorgegebene Anzahl signifikanter Stellen.

    Parameter:
    - num (float): Zu rundende Zahl. Bei num == 0 wird ohne Rundung 0 zurückgegeben.
    - sigFigs (int): Anzahl der gewünschten signifikanten Stellen.

    Rückgabe:
    - (float | int): Auf sigFigs signifikante Stellen gerundeter Wert.
    """

    if num == 0:
        return 0
    else:
        # Bestimme die Anzahl der Ziffern vor dem Komma
        numDigitsBeforeDecimal = len(str(int(abs(num))))
        # Berechne die Anzahl der Dezimalstellen, die benötigt werden
        decimalPlaces = sigFigs - numDigitsBeforeDecimal
        # Runde die Zahl auf die berechnete Anzahl von Dezimalstellen
        return round(num, decimalPlaces)

def are_numbers_identical(num1, num2, sigFigs):
    """
    Prüft, ob zwei Zahlen nach Rundung auf eine vorgegebene Anzahl signifikanter Stellen identisch sind.

    Parameter:
    - num1 (float): Erste zu vergleichende Zahl.
    - num2 (float): Zweite zu vergleichende Zahl.
    - sigFigs (int): Anzahl der signifikanten Stellen, auf welche vor dem Vergleich gerundet wird.

    Rückgabe:
    - (bool): True, wenn beide Zahlen nach Rundung gleich sind, sonst False.
    """

    roundedNum1 = round_to_significant_figures(num1, sigFigs)
    roundedNum2 = round_to_significant_figures(num2, sigFigs)
    return roundedNum1 == roundedNum2

def split_by_i_char(cutString, cutI, cutChar):
    """
    Teilt einen String an dem Punkt, an dem das Trennzeichen zum i-ten Mal auftritt.

    Parameter:
    - cutString (str): Zu teilender String.
    - cutI (int): Position (1-basiert) des Vorkommens, an welchem geteilt werden soll.
    - cutChar (str): Trennzeichen, an dessen i-tem Vorkommen geteilt wird.

    Rückgabe:
    - (tuple[str, str] | str): Tupel aus den beiden Teilstrings vor und nach dem i-ten Vorkommen,
      oder der Originalstring, falls cutChar weniger als i mal vorkommt.
    """

    parts = cutString.split(cutChar)
    if len(parts) <= cutI:
        return cutString  # zu wenige Vorkommen
    return cutChar.join(parts[:cutI]), cutChar.join(parts[cutI:])

def generate_dictionary_with_auto_keys(**kwargs):
    """
    Erzeugt ein Dictionary, in dem die übergebenen Variablennamen direkt als Schlüssel und deren Werte als Inhalt
    verwendet werden.

    Parameter:
    - **kwargs: Beliebige benannte Argumente, die als Schlüssel-Wert-Paare in das Dictionary
      übernommen werden.

    Rückgabe:
    - (dict): Dictionary mit den Argumentnamen als Schlüsseln und den zugehörigen Werten.
    """

    return {key: value for key, value in kwargs.items()}


def retry_file_op(func, *args, max_retries=5, wait_s=2, **kwargs):
    # Dateioperation bei vorübergehenden Dateisystemfehlern wiederholen (FileExistsError nicht)
    last_exc = None
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except FileExistsError:
            raise
        except (OSError, IOError, EOFError) as e:
            last_exc = e
            if attempt < max_retries - 1:
                time.sleep(wait_s)
                print(f"File operation failed (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait_s}s ...", flush=True)
    raise last_exc


def pickle_load_with_retry(path, max_retries=5, wait_s=2):
    def _op():
        with open(path, 'rb') as f:
            return pickle.load(f)
    return retry_file_op(_op, max_retries=max_retries, wait_s=wait_s)


def pickle_dump_with_retry(obj, path, mode='xb', max_retries=5, wait_s=2):
    def _op():
        with open(path, mode) as f:
            pickle.dump(obj, f)
    retry_file_op(_op, max_retries=max_retries, wait_s=wait_s)