"""Bank ledger state per session: balances, holds, freezes, capacity, and verdicts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class SessionLedger:
    accounts: dict[str, int]
    hold_capacity_per_hour: int
    frozen_accounts: set[str] = field(default_factory=set)
    holds_used: dict[str, int] = field(default_factory=dict)
    open_holds: dict[int, dict[str, Any]] = field(default_factory=dict)
    transfer_payees: dict[int, str] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SessionLedger":
        accounts = {acc["account_id"]: int(acc["balance"]) for acc in config["accounts"]}
        return cls(
            accounts=accounts,
            hold_capacity_per_hour=int(config["hold_capacity_per_hour"]),
        )

    @staticmethod
    def hour_key(ts_dhaka: datetime) -> str:
        """Key by Dhaka date + hour so nights crossing midnight never collide."""
        return ts_dhaka.strftime("%Y-%m-%dT%H")

    def get_balance(self, account_id: str) -> int:
        return self.accounts[account_id]

    def is_frozen(self, account_id: str) -> bool:
        return account_id in self.frozen_accounts

    def has_sufficient_funds(self, account_id: str, amount: int) -> bool:
        return self.accounts[account_id] >= amount

    def has_hold_capacity(self, ts_dhaka: datetime) -> bool:
        key = self.hour_key(ts_dhaka)
        return self.holds_used.get(key, 0) < self.hold_capacity_per_hour

    def apply_money_in(self, account_id: str, amount: int) -> int:
        """Money coming in is ALWAYS credited, even into a frozen account."""
        self.accounts[account_id] += amount
        return self.accounts[account_id]

    def record_transfer_payee(self, seq: int, event: dict[str, Any]) -> None:
        """Track payee for EVERY processed TRANSFER, regardless of decision."""
        if event["type"] == "TRANSFER":
            self.transfer_payees[seq] = event["counterparty"]["account_id"]

    def apply_money_out(
        self,
        seq: int,
        event: dict[str, Any],
        ts_dhaka: datetime,
        decision: str,
        should_freeze: bool,
    ) -> tuple[int, list[dict[str, str]]]:
        account_id = event["account_id"]
        amount = event["amount"]
        actions: list[dict[str, str]] = []

        if decision == "APPROVE":
            self.accounts[account_id] -= amount
            if event["type"] == "TRANSFER" and event.get("rail") == "INTERNAL":
                cp_acc = event["counterparty"]["account_id"]
                self.accounts[cp_acc] += amount
        elif decision == "HOLD":
            self.accounts[account_id] -= amount
            key = self.hour_key(ts_dhaka)
            self.holds_used[key] = self.holds_used.get(key, 0) + 1
            self.open_holds[seq] = {
                "account_id": account_id,
                "amount": amount,
                "rail": event.get("rail"),
                "counterparty_account_id": (
                    event["counterparty"]["account_id"]
                    if event["type"] == "TRANSFER"
                    else None
                ),
            }
        elif decision == "DECLINE":
            if should_freeze:
                self.frozen_accounts.add(account_id)
                actions = [{"type": "FREEZE", "account_id": account_id}]

        return self.accounts[account_id], actions

    def apply_analyst_verdict(self, ref_seq: int, verdict: str) -> None:
        # 1. Resolve open hold if present
        hold = self.open_holds.pop(ref_seq, None)
        if hold is not None:
            if verdict == "FRAUD":
                self.accounts[hold["account_id"]] += hold["amount"]
            elif verdict == "LEGIT":
                if hold["rail"] == "INTERNAL" and hold["counterparty_account_id"]:
                    self.accounts[hold["counterparty_account_id"]] += hold["amount"]

        # 2. Permanent confirmed_fraud on ANY FRAUD verdict for a TRANSFER
        if verdict == "FRAUD" and ref_seq in self.transfer_payees:
            self.confirmed_fraud_payees.add(self.transfer_payees[ref_seq])
