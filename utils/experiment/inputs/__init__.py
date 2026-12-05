def percent(rule):
    value = rule["percent"]
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError("percent must be an integer from 0 to 100")
    return value
