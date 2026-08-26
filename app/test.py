# import timeit
# import hashlib
# import xxhash

# # 准备不同长度的测试文本
# short_text = "Hello, world!"
# medium_text = "This is a medium-length sentence used for performance testing." * 10
# long_text = "Natural language processing enables computers to understand human language. " * 200  # ~10KB

# texts = {
#     "Short (~20B)": short_text,
#     "Medium (~500B)": medium_text,
#     "Long (~10KB)": long_text
# }

# def test_md5(text):
#     return hashlib.md5(text.encode('utf-8')).hexdigest()

# def test_xxh64(text):
#     return xxhash.xxh64(text.encode('utf-8')).hexdigest()

# # 运行速度对比
# def benchmark():
#     print(f"{'Text Size':<15} {'MD5 (ops/sec)':<18} {'xxHash64 (ops/sec)':<20} {'Speedup (xxHash/MD5)':<10}")
#     print("-" * 70)
    
#     for name, text in texts.items():
#         # 测试 MD5
#         md5_time = timeit.timeit(lambda: test_md5(text), number=10000)
#         md5_ops_per_sec = 10000 / md5_time

#         # 测试 xxHash64
#         xxh_time = timeit.timeit(lambda: test_xxh64(text), number=10000)
#         xxh_ops_per_sec = 10000 / xxh_time

#         speedup = xxh_ops_per_sec / md5_ops_per_sec

#         print(f"{name:<15} {md5_ops_per_sec:,.0f}{' ops/s':<12} {xxh_ops_per_sec:,.0f}{' ops/s':<13} {speedup:.2f}x")

# if __name__ == "__main__":
#     # 确保 xxhash 已安装
#     try:
#         import xxhash
#     except ImportError:
#         print("请先安装 xxhash: pip install xxhash")
#         exit(1)

#     benchmark()



import os
print(os.cpu_count())