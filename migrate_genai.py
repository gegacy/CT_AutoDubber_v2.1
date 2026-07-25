import codecs

def patch_main():
    with codecs.open('main.py', 'r', 'utf-8') as f:
        content = f.read()

    # Replace imports
    content = content.replace("import google.generativeai as genai", "from google import genai")
    
    # Replace key validation
    target_validation1 = """            try:
                import google.generativeai as genai
                genai.configure(api_key=key)
                genai.list_models()
                valid_keys.append(key)
                self.write_log(f"[API CHECK] Key #{i+1} verified successfully. (ACTIVE)", "green")
            except Exception as e:"""
    replacement_validation1 = """            try:
                from google import genai
                client = genai.Client(api_key=key)
                next(client.models.list())
                valid_keys.append(key)
                self.write_log(f"[API CHECK] Key #{i+1} verified successfully. (ACTIVE)", "green")
            except Exception as e:"""
    if target_validation1 in content:
        content = content.replace(target_validation1, replacement_validation1)
    
    target_validation2 = """            try:
                genai.configure(api_key=key)
                
                genai.list_models()
                valid_keys.append(key)
            except Exception:"""
    replacement_validation2 = """            try:
                client = genai.Client(api_key=key)
                next(client.models.list())
                valid_keys.append(key)
            except Exception:"""
    if target_validation2 in content:
        content = content.replace(target_validation2, replacement_validation2)
        
    with codecs.open('main.py', 'w', 'utf-8') as f:
        f.write(content)

def patch_dubber_core():
    with codecs.open('dubber_core.py', 'r', 'utf-8') as f:
        content = f.read()

    # Imports
    content = content.replace("from google import generativeai as genai", "from google import genai")
    
    # Translation and detection logic
    # Find block 1: genai.configure(api_key=key)\n                model = genai.GenerativeModel(self.model_name)
    content = content.replace("genai.configure(api_key=key)\n                model = genai.GenerativeModel(self.model_name)", "client = genai.Client(api_key=key)")
    content = content.replace("response = model.generate_content(prompt)", "response = client.models.generate_content(model=self.model_name, contents=prompt)")
    
    content = content.replace("genai.configure(api_key=current_key)\n                        model = genai.GenerativeModel(self.model_name)", "client = genai.Client(api_key=current_key)")
    
    # There's a case where it's self.api_key
    content = content.replace("genai.configure(api_key=self.api_key)", "client = genai.Client(api_key=self.api_key)")
    
    with codecs.open('dubber_core.py', 'w', 'utf-8') as f:
        f.write(content)

patch_main()
patch_dubber_core()
print("Migration to google.genai complete!")
