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
