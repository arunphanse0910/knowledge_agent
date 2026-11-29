from django import template

register = template.Library()


@register.filter
def percentage(value):
    """
    Convert a decimal ratio such as 0.65 into '65.0%'.
    """
    if value is None:
        return "N/A"

    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "N/A"