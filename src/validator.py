"""DataValidator: counts data-quality problems with core Python (no pandas).

Design: every rule is a small Check object with the same run(row) method.
The validator loops over a list of checks without caring which kind each one is
(polymorphism). Adding a new rule = adding one line to build_default_checks().
"""

# --- Rules (constants) -------------------------------------------------------

# set: the columns the project cannot work without. "Is X present?" is instant,
# and REQUIRED_COLUMNS - found_columns lists every missing column in one step.
REQUIRED_COLUMNS = {
    "Management", "Age", "Sex", "Height", "BMI", "Body_Temperature",
    "WBC_Count", "CRP", "Appendix_Diameter", "Alvarado_Score", "Peritonitis",
}

# dict of tuples: column -> (lowest possible, highest possible) value for a child.
# A tuple is used because a medical limit must never change while the program runs.
VALID_RANGES = {
    "Age": (0, 18.99),
    "BMI": (10, 60),
    "Height": (40, 220),
    "Weight": (2, 200),
    "Body_Temperature": (30, 43),
    "WBC_Count": (0, 100),
    "Neutrophil_Percentage": (0, 100),
    "RBC_Count": (1, 8),
    "Hemoglobin": (3, 25),
    "RDW": (5, 30),
    "Thrombocyte_Count": (10, 2000),
    "CRP": (0, 500),
    "Appendix_Diameter": (1, 30),
    "Alvarado_Score": (0, 10),
    "Paedriatic_Appendicitis_Score": (0, 10),
}

YES_NO = {"yes", "no"}
URINE_LEVELS = {"no", "+", "++", "+++"}

# dict of sets: column -> the only text values that are allowed.
ALLOWED_VALUES = {
    "Sex": {"male", "female"},
    "Appendix_on_US": YES_NO, "Migratory_Pain": YES_NO, "Lower_Right_Abd_Pain": YES_NO,
    "Contralateral_Rebound_Tenderness": YES_NO, "Coughing_Pain": YES_NO, "Nausea": YES_NO,
    "Loss_of_Appetite": YES_NO, "Neutrophilia": YES_NO, "Dysuria": YES_NO,
    "Psoas_Sign": YES_NO, "Ipsilateral_Rebound_Tenderness": YES_NO,
    "US_Performed": YES_NO, "Free_Fluids": YES_NO,
    "Ketones_in_Urine": URINE_LEVELS, "RBC_in_Urine": URINE_LEVELS, "WBC_in_Urine": URINE_LEVELS,
    "Peritonitis": {"no", "local", "generalized"},
    "Stool": {"normal", "constipation", "diarrhea", "constipation, diarrhea"},
    "Management": {"conservative", "primary surgical", "secondary surgical",
                   "simultaneous appendectomy"},
}


# --- Check classes ------------------------------------------------------------

class Check:
    """Base class: one rule about one column. Subclasses decide what 'bad' means."""

    problem = "generic"

    def __init__(self, column):
        self.column = column

    def run(self, row):
        """Return True if the row breaks this rule. Missing values are not counted here."""
        raise NotImplementedError


class RangeCheck(Check):
    problem = "out_of_range"

    def __init__(self, column, low, high):
        super().__init__(column)
        self.low, self.high = low, high

    def run(self, row):
        value = row.get(self.column)
        if value is None:
            return False
        try:
            number = float(value)
        except ValueError:
            return True  # text where a number should be is also a problem
        return not (self.low <= number <= self.high)


class CategoryCheck(Check):
    problem = "unknown_category"

    def __init__(self, column, allowed):
        super().__init__(column)
        self.allowed = allowed

    def run(self, row):
        value = row.get(self.column)
        return value is not None and value not in self.allowed


class InfantHeightCheck(Check):
    """A rule across two columns: a child under 1 year cannot be taller than 100 cm."""
    problem = "inconsistent"

    def __init__(self):
        super().__init__("Age")

    def run(self, row):
        age, height = row.get("Age"), row.get("Height")
        if age is None or height is None:
            return False
        return float(age) < 1 and float(height) > 100


def build_default_checks():
    checks = [RangeCheck(col, low, high) for col, (low, high) in VALID_RANGES.items()]
    checks += [CategoryCheck(col, allowed) for col, allowed in ALLOWED_VALUES.items()]
    checks.append(InfantHeightCheck())
    return checks


# --- Validator ----------------------------------------------------------------

class DataValidator:
    def __init__(self, checks=None):
        self._checks = checks if checks is not None else build_default_checks()

    def check_columns(self, columns):
        """Raise an error if a required column is missing from the file."""
        absent = REQUIRED_COLUMNS - set(columns)
        if absent:
            raise ValueError(f"Columns missing from the data file: {sorted(absent)}")

    def validate(self, rows):
        """Count every problem. Returns a dict report.

        rows: list of dicts (from DataLoader.read_rows)
        """
        if not rows:
            raise ValueError("The data file has no rows")
        self.check_columns(rows[0].keys())

        counts = {"rows": len(rows), "complete_rows": 0, "missing_values": 0,
                  "out_of_range": 0, "unknown_category": 0, "inconsistent": 0}
        missing_per_column = {}   # dict: column -> how many missing
        bad_cells = []            # list of (line number, column, problem): keeps file order
        seen = set()              # set of row "fingerprints" to find duplicate rows
        duplicates = 0

        for line_no, row in enumerate(rows, start=2):  # line 1 is the header
            row_missing = 0
            for col, value in row.items():
                if value is None:
                    row_missing += 1
                    missing_per_column[col] = missing_per_column.get(col, 0) + 1
            counts["missing_values"] += row_missing
            if row_missing == 0:
                counts["complete_rows"] += 1

            for check in self._checks:
                if check.run(row):
                    counts[check.problem] += 1
                    bad_cells.append((line_no, check.column, check.problem))

            fingerprint = tuple(row.values())  # tuple: hashable, so it can go in a set
            if fingerprint in seen:
                duplicates += 1
            seen.add(fingerprint)

        counts["duplicate_rows"] = duplicates
        return {"counts": counts,
                "missing_per_column": dict(sorted(missing_per_column.items(),
                                                  key=lambda item: item[1], reverse=True)),
                "bad_cells": bad_cells}

    @staticmethod
    def print_report(report, top=5):
        c = report["counts"]
        print(f"Rows: {c['rows']} | complete rows: {c['complete_rows']} | "
              f"duplicates: {c['duplicate_rows']}")
        print(f"Missing cells: {c['missing_values']} | out of range: {c['out_of_range']} | "
              f"unknown category: {c['unknown_category']} | inconsistent: {c['inconsistent']}")
        print("Most-missing columns:", list(report["missing_per_column"].items())[:top])
        for line_no, col, problem in report["bad_cells"]:
            print(f"  line {line_no}: {col} -> {problem}")
