import argparse


def parse_bool(value: str) -> bool:
    """Parse a string value into a boolean.
    
    Args:
        value: String representation of a boolean value.
               Truthy values: "1", "true", "t", "yes", "y" (case-insensitive)
               Falsy values: "0", "false", "f", "no", "n" (case-insensitive)
    
    Returns:
        Boolean value parsed from the string.
        
    Raises:
        argparse.ArgumentTypeError: If the value cannot be parsed as a boolean.
    """
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y"}:
        return True
    if normalized in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")
