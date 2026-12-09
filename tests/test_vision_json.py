import pytest

from revy.schemas import ChargeExtraction
from revy.vision import _json_from_text


def test_parses_plain_json():
    assert _json_from_text('{"vendor_name":"Example","total":12.5}') == {"vendor_name": "Example", "total": 12.5}


def test_parses_json_code_fence():
    assert _json_from_text('```json\n{"total": 12}\n```') == {"total": 12}


def test_rejects_non_json():
    with pytest.raises(ValueError):
        _json_from_text("There is no JSON in this response")


def test_extraction_coerces_currency_formatted_amounts():
    extraction = ChargeExtraction.from_untrusted_json(
        {
            "subtotal": "$1,234.50",
            "selected_charge": {"description": "Cloud usage", "amount": "($320.45)"},
        }
    )
    assert extraction.subtotal == 1234.5
    assert extraction.selected_charge is not None
    assert extraction.selected_charge.amount == -320.45
