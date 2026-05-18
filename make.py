from proxy_generator_official import SmartproxyGenerator, ProxyCredentials

# Your credentials
creds = ProxyCredentials(
    username="smart-ay3zwvyjbn4t_area-TR",  # Your current username
    password="ZQ5kAYXikGpkTKhW",
    host="gate.decodo.com",  # or "proxy.smartproxy.net"
    port=7000,  # or 3120
)

gen = SmartproxyGenerator(creds)

# Generate 10 proxies with rotation
proxies = gen.generate_proxy_list(
    count=10,
    countries=["tr", "us", "gb", "de", "fr"],
    sessionduration=30
)

# Export to backend format
backend_config = gen.export_backend_config(proxies[0])