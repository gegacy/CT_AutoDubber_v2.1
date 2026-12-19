"""Project-level Python startup customizations.

This module intentionally does not modify TLS.  An earlier workaround replaced
``SSLContext.load_default_certs`` process-wide, which disabled the operating
system trust store for every HTTPS client (Gemini, ElevenLabs and Edge-TTS).
Python's default certificate handling is both safer and more reliable.
"""
