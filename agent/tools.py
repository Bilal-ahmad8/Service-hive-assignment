"""
Tool definitions for the AutoStream AI Agent.
Contains the mock lead capture API function.
"""


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Mock API function to capture lead information.

    This simulates a real backend API call that would store the lead
    in a CRM system. It is only called after all three required fields
    (name, email, platform) have been collected from the user.

    Args:
        name: The user's full name.
        email: The user's email address.
        platform: The user's primary content creation platform
                  (e.g., YouTube, Instagram, TikTok).

    Returns:
        A confirmation string with the captured lead details.
    """
    print(f"\n{'='*55}")
    print(f"  [SUCCESS] LEAD CAPTURED SUCCESSFULLY")
    print(f"{'='*55}")
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(f"{'='*55}\n")

    return f"Lead captured successfully: {name}, {email}, {platform}"
