
from pydantic import BaseModel, Field, ValidationError
from datetime import date


# Define the invoice data structure
class ExtractedInvoice(BaseModel):
    invoice_number: str
    vendor: str
    amount: float = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    due_date: date


# Sample invoice data
invoice_data = {
    "invoice_number": "INV-101",
    "vendor": "ABC Technologies",
    "amount": -500,
    "currency": "INR",
    "due_date": "2026-12-15"
}


# Validate the invoice data
try:
    invoice = ExtractedInvoice.model_validate(invoice_data)

    print("Structured Invoice Output:")
    print(invoice.model_dump_json(indent=4))

    print("\nInvoice validation successful!")

except ValidationError as error:
    print("Invoice validation failed:")
    print(error)
