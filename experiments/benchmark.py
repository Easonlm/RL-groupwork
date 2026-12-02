"""运行固定泛化场景，参数沿用统一评估入口。"""
import sys

from experiments.evaluate import main


if __name__ == "__main__":
    sys.argv[1:1] = ["--split", "generalization"]
    main()
