"""SAML-D rewritten in IBM's format."""

import pytest

from detektive_ml.adapters import HEADER, SAML_CURRENCIES, SAML_FORMATS, saml_d
from detektive_ml.data import read_raw_csv

SAML_HEADER = (
    "Time,Date,Sender_account,Receiver_account,Amount,Payment_currency,Received_currency,"
    "Sender_bank_location,Receiver_bank_location,Payment_type,Is_laundering,Laundering_type"
)


def test_saml_d_becomes_ibm_format_in_time_order(tmp_path):
    src = tmp_path / "SAML-D.csv"
    src.write_text(
        SAML_HEADER
        + "\n"
        + "10:35:19,2022-10-07,111,222,1459.15,UK pounds,UK pounds,UK,UK,Cash Deposit,0,Normal_Cash_Deposits\n"
        + "10:35:20,2022-10-07,333,444,6019.6,UK pounds,Dirham,UK,UAE,Cross-border,1,Layered_Fan_Out\n"
        + "09:00:00,2022-10-07,555,111,10,Euro,Euro,Spain,UK,Debit card,0,Normal_Small_Fan_Out\n"
    )
    out = tmp_path / "SAML-D_Trans.csv"
    stats = saml_d(src, out)
    assert stats["rows"] == 3 and stats["laundering"] == 1
    lines = out.read_text().splitlines()
    assert lines[0] == HEADER
    assert lines[1] == "2022/10/07 09:00,Spain,555,UK,111,10.0,Euro,10.0,Euro,Bitcoin,0"
    assert lines[3] == "2022/10/07 10:35,UK,333,UAE,444,6019.6,Saudi Riyal,6019.6,UK Pound,Wire,1"
    # and the rest of the pipeline reads it like any IBM file
    df = read_raw_csv(out)
    assert df["payment_format"].to_list() == ["Bitcoin", "Cash", "Wire"]


def test_saml_d_mappings_keep_every_value_distinct():
    assert len(set(SAML_FORMATS.values())) == len(SAML_FORMATS)
    assert len(set(SAML_CURRENCIES.values())) == len(SAML_CURRENCIES)


def test_saml_d_refuses_values_it_does_not_know(tmp_path):
    src = tmp_path / "SAML-D.csv"
    src.write_text(SAML_HEADER + "\n10:00:00,2022-10-07,1,2,5,UK pounds,UK pounds,UK,UK,Carrier pigeon,0,x\n")
    with pytest.raises(SystemExit, match="Carrier pigeon"):
        saml_d(src, tmp_path / "out.csv")


EXPORT = (
    "txn_ref,txn_time,debit_account,debit_ifsc,credit_account,credit_ifsc,amount,ccy,channel,str_filed\n"
    'T0091822,2026-11-03 14:02:51,50100234112,HDFC0001234,912010044551,UTIB0000456,"49,000.00",INR,UPI,N\n'
    "T0091790,2026-11-03 09:15:00,912010044551,UTIB0000456,50100234112,HDFC0001234,120.5,INR,NEFT,Y\n"
    "T0091801,not a time,1,X,2,Y,10,INR,UPI,N\n"
    "T0091805,2026-11-03 10:00:00,,X,2,Y,10,INR,UPI,N\n"
)


def example_mapping():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "adapters" / "example-bank.toml"


def test_a_bank_export_maps_onto_ibm_format(tmp_path, monkeypatch):
    from detektive_ml.adapters import mapped

    monkeypatch.setenv("DETEKTIVE_SALT", "a secret of sixteen or more")
    src = tmp_path / "export.csv"
    src.write_text(EXPORT)
    out = tmp_path / "bank_Trans.csv"
    r = mapped(src, example_mapping(), out)
    assert r["read"] == 4 and r["written"] == 2 and r["labelled"] == 1
    assert r["dropped"] == {"unreadable time": 1, "no sender or receiver": 1}
    lines = out.read_text().splitlines()
    assert lines[0] == HEADER
    # in time order, amounts without separators, channels and labels mapped
    first, second = (line.split(",") for line in lines[1:])
    assert first[0] == "2026/11/03 09:15" and first[9] == "Wire" and first[10] == "1"
    assert second[5] == "49000.0" and second[6] == "Rupee" and second[9] == "ACH"
    # accounts hashed, the same account the same way in both directions
    assert first[2] == second[4] and first[4] == second[2]
    assert "912010044551" not in out.read_text()
    assert len(first[2]) == 16
    # and the pipeline reads it like any IBM file
    assert read_raw_csv(out).height == 2
    # the bank's references, by the row number the replayer will use as tx_id
    refs = (tmp_path / "bank_Trans.references.csv").read_text().splitlines()
    assert refs == ["tx_id,reference", "0,T0091790", "1,T0091822"]


def test_a_reference_used_twice_stops_the_run(tmp_path, monkeypatch):
    from detektive_ml.adapters import mapped

    monkeypatch.setenv("DETEKTIVE_SALT", "a secret of sixteen or more")
    src = tmp_path / "export.csv"
    src.write_text(EXPORT.replace("T0091790", "T0091822"))
    with pytest.raises(SystemExit, match="T0091822"):
        mapped(src, example_mapping(), tmp_path / "out.csv")


def test_unknown_channels_stop_the_run(tmp_path, monkeypatch):
    from detektive_ml.adapters import mapped

    monkeypatch.setenv("DETEKTIVE_SALT", "a secret of sixteen or more")
    src = tmp_path / "export.csv"
    src.write_text(EXPORT.replace("NEFT", "SWIFT"))
    with pytest.raises(SystemExit, match="SWIFT"):
        mapped(src, example_mapping(), tmp_path / "out.csv")


def test_hashing_needs_a_real_secret(tmp_path, monkeypatch):
    from detektive_ml.adapters import mapped

    monkeypatch.delenv("DETEKTIVE_SALT", raising=False)
    src = tmp_path / "export.csv"
    src.write_text(EXPORT)
    with pytest.raises(SystemExit, match="DETEKTIVE_SALT"):
        mapped(src, example_mapping(), tmp_path / "out.csv")
