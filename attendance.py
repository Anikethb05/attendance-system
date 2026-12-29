import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class Session:
    person_id: str
    entry_time: datetime
    exit_time: datetime | None = None

    @property
    def hours_spent(self):
        if self.exit_time is None:
            return None
        return round((self.exit_time - self.entry_time).total_seconds() / 3600, 4)

    def as_row(self):
        return {
            "PersonID":   self.person_id,
            "Date":       self.entry_time.strftime("%Y-%m-%d"),
            "EntryTime":  self.entry_time.strftime("%H:%M:%S"),
            "ExitTime":   self.exit_time.strftime("%H:%M:%S") if self.exit_time else "",
            "HoursSpent": str(self.hours_spent) if self.hours_spent is not None else "",
        }


_FIELDS = ["PersonID", "Date", "EntryTime", "ExitTime", "HoursSpent"]


class AttendanceLedger:
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        self._active: dict[str, Session] = {}
        self._pending: list[Session] = []
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=_FIELDS).writeheader()

    def enter(self, person_id: str):
        if person_id in self._active:
            return
        self._active[person_id] = Session(person_id=person_id, entry_time=datetime.now())
        print(f"[Attendance] ENTRY  {person_id}  @ {self._active[person_id].entry_time.strftime('%H:%M:%S')}")

    def exit(self, person_id: str):
        if person_id not in self._active:
            return
        session = self._active.pop(person_id)
        session.exit_time = datetime.now()
        self._pending.append(session)
        print(f"[Attendance] EXIT   {person_id}  @ {session.exit_time.strftime('%H:%M:%S')}  ({session.hours_spent:.2f}h)")
        self._flush()

    def close(self):
        for person_id in list(self._active.keys()):
            self.exit(person_id)
        self._flush()

    def currently_inside(self):
        return list(self._active.keys())

    def summary(self):
        import pandas as pd
        if not self.csv_path.exists():
            return
        df = pd.read_csv(self.csv_path)
        df["HoursSpent"] = pd.to_numeric(df["HoursSpent"], errors="coerce")
        print(f"\n── {self.csv_path.name} ──")
        print(df.groupby("PersonID")["HoursSpent"]
              .agg(Sessions="count", TotalHours="sum", AvgHours="mean")
              .round(2).to_string())

    def _flush(self):
        if not self._pending:
            return
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=_FIELDS)
            for s in self._pending:
                writer.writerow(s.as_row())
        self._pending.clear()
