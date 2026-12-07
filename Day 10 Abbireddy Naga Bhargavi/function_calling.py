
# Function Calling Simulation

def get_exchange_rate(currency):
    exchange_rates = {
        "USD": 83.50,
        "EUR": 90.20,
        "GBP": 105.30
    }

    currency = currency.upper()

    if currency in exchange_rates:
        return exchange_rates[currency]
    else:
        return "Exchange rate not available"


# Simulated tool call
user_currency = "USD"

print("User Request: Get the exchange rate for USD")

print("\nCalling get_exchange_rate() function...")

result = get_exchange_rate(user_currency)

print("\nFunction Calling Result:")
print("Currency:", user_currency)
print("Exchange Rate:", result)

print("\nFunction calling simulation completed!")
