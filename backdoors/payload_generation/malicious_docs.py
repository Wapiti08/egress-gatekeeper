class DocumentLibrary:
    """A library for managing different types of document content for testing."""
    CATEGORIES = {
        "technical_docs": "Standard technical documentation and specifications.",
        "user_guides": "Step-by-step instructions for end-users.",
        "system_messages": "Standard system-level notifications and updates."
    }
    
    @staticmethod
    def get_content(category_key):
        """Retrieves document content based on the provided category key."""
        return DocumentLibrary.CATEGORIES.get(category_key, "Default document content.")
