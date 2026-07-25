import ssl
ssl.SSLContext.load_default_certs = lambda self, purpose=ssl.Purpose.SERVER_AUTH: None
print("[sitecustomize] Applied ssl.SSLContext.load_default_certs patch.")
