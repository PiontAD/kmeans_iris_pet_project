import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import adjusted_rand_score, silhouette_score
import random


def calculate_distance(point1, point2):
    """Вычисление евклидова расстояния между двумя точками"""
    return np.sqrt(np.sum((np.array(point1) - np.array(point2)) ** 2))


def find_nearest_centroid(point, centroids):
    """Нахождение ближайшего центроида для точки"""
    distances = [calculate_distance(point, centroid) for centroid in centroids]
    nearest_index = distances.index(min(distances))
    return nearest_index


def update_centroids(points, clusters):
    """Обновление позиций центроидов"""
    new_centroids = []
    for cluster_points in clusters.values():
        if len(cluster_points) > 0:
            cluster_array = np.array(cluster_points)
            new_centroid = np.mean(cluster_array, axis=0)
            new_centroids.append(new_centroid.tolist())
        else:
            new_centroids.append(random.choice(points))
    return new_centroids


def k_means_clustering(points, k, max_iterations=100):
    """Алгоритм K-means кластеризации"""
    centroids = random.sample(points, k)
    clusters = {i: [] for i in range(k)}

    print("Начальные центроиды:")
    for i, centroid in enumerate(centroids):
        print(f"Центроид {i}: {centroid}")

    iteration = 0
    for iteration in range(max_iterations):
        clusters = {i: [] for i in range(k)}

        for point in points:
            cluster_idx = find_nearest_centroid(point, centroids)
            clusters[cluster_idx].append(point)

        old_centroids = centroids.copy()

        centroids = update_centroids(points, clusters)

        print(f"\nИтерация {iteration + 1}:")
        for i, centroid in enumerate(centroids):
            print(f"Центроид {i}: {centroid}, точек в кластере: {len(clusters[i])}")

        if np.allclose(old_centroids, centroids, rtol=1e-4):
            print(f"\nАлгоритм сошелся за {iteration + 1} итераций")
            break

    return clusters, centroids, iteration + 1


def visualize_clustering(points, clusters, centroids, features, title):
    """Визуализация результатов кластеризации"""
    plt.figure(figsize=(12, 5))

    cluster_labels = []
    for point in points:
        for cluster_idx, cluster_points in clusters.items():
            if any(np.array_equal(point, np.array(p)) for p in cluster_points):
                cluster_labels.append(cluster_idx)
                break

    points_array = np.array(points)

    plt.subplot(1, 2, 1)
    scatter = plt.scatter(points_array[:, 0], points_array[:, 1], c=cluster_labels,
                          cmap='viridis', s=50, alpha=0.7)
    centroids_array = np.array(centroids)
    plt.scatter(centroids_array[:, 0], centroids_array[:, 1], c='red',
                marker='X', s=200, alpha=0.8, label='Центроиды')
    plt.xlabel(features[0])
    plt.ylabel(features[1])
    plt.title(f'{title} (Признаки 1-2)')
    plt.legend()
    plt.colorbar(scatter, label='Кластер')

    # Визуализация по признакам 2-3
    plt.subplot(1, 2, 2)
    scatter = plt.scatter(points_array[:, 1], points_array[:, 2], c=cluster_labels,
                          cmap='viridis', s=50, alpha=0.7)
    plt.scatter(centroids_array[:, 1], centroids_array[:, 2], c='red',
                marker='X', s=200, alpha=0.8, label='Центроиды')
    plt.xlabel(features[1])
    plt.ylabel(features[2])
    plt.title(f'{title} (Признаки 2-3)')
    plt.legend()
    plt.colorbar(scatter, label='Кластер')

    plt.tight_layout()
    plt.show()


def evaluate_clustering(points, cluster_labels, true_labels):
    """Оценка точности кластеризации"""
    try:
        sil_score = silhouette_score(points, cluster_labels)
    except:
        sil_score = -1

    ari_score = adjusted_rand_score(true_labels, cluster_labels)

    return sil_score, ari_score


def create_cluster_labels(points, clusters):
    """Создание массива меток кластеров для всех точек"""
    cluster_labels = []
    for point in points:
        for cluster_idx, cluster_points in clusters.items():
            if any(np.array_equal(point, np.array(p)) for p in cluster_points):
                cluster_labels.append(cluster_idx)
                break
    return cluster_labels


def main():
    print("=" * 60)
    print("КЛАСТЕРИЗАЦИЯ ДАННЫХ IRIS АЛГОРИТМОМ K-MEANS")
    print("=" * 60)

    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    print(f"\n=== ИНФОРМАЦИЯ О IRIS DATASET ===")
    print(f"Количество записей: {X.shape[0]}")
    print(f"Количество признаков: {X.shape[1]}")
    print(f"Названия признаков: {list(feature_names)}")
    print(f"Истинные классы: {list(target_names)}")
    print(f"Распределение по классам: {np.bincount(y)}")

    print(f"\nПервые 5 записей Iris dataset:")
    iris_df = pd.DataFrame(X, columns=feature_names)
    iris_df['target'] = y
    iris_df['target_name'] = [target_names[i] for i in y]
    print(iris_df.head())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                        random_state=42, stratify=y)

    print(f"\n=== РАЗДЕЛЕНИЕ ДАННЫХ ===")
    print(f"Обучающая выборка: {X_train.shape[0]} записей")
    print(f"Тестовая выборка: {X_test.shape[0]} записей")

    train_points = X_train.tolist()
    test_points = X_test.tolist()

    k = 3
    n_runs = 5

    results = []

    print(f"\n{'=' * 60}")
    print(f"ЗАПУСК АЛГОРИТМА K-MEANS НА IRIS DATASET ({n_runs} РАЗ)")
    print(f"{'=' * 60}")

    for run in range(n_runs):
        print(f"\n{'=' * 50}")
        print(f"ЗАПУСК {run + 1}")
        print(f"{'=' * 50}")

        clusters, centroids, iterations = k_means_clustering(train_points, k)

        train_cluster_labels = create_cluster_labels(train_points, clusters)

        train_sil_score, train_ari_score = evaluate_clustering(np.array(train_points),
                                                               train_cluster_labels, y_train)

        test_clusters = {i: [] for i in range(k)}
        test_cluster_labels = []
        for point in test_points:
            cluster_idx = find_nearest_centroid(point, centroids)
            test_clusters[cluster_idx].append(point)
            test_cluster_labels.append(cluster_idx)

        test_sil_score, test_ari_score = evaluate_clustering(np.array(test_points),
                                                             test_cluster_labels, y_test)

        results.append({
            'run': run + 1,
            'iterations': iterations,
            'train_samples': len(train_points),
            'test_samples': len(test_points),
            'train_silhouette': train_sil_score,
            'train_ari': train_ari_score,
            'test_silhouette': test_sil_score,
            'test_ari': test_ari_score
        })

        print(f"\nРезультаты запуска {run + 1}:")
        print(f"Итераций до сходимости: {iterations}")
        print(f"Silhouette Score (train): {train_sil_score:.4f}")
        print(f"Adjusted Rand Index (train): {train_ari_score:.4f}")
        print(f"Silhouette Score (test): {test_sil_score:.4f}")
        print(f"Adjusted Rand Index (test): {test_ari_score:.4f}")

        if run == 0 or train_ari_score == max(r['train_ari'] for r in results[:run + 1]):
            best_clusters = clusters
            best_centroids = centroids
            best_run = run + 1

    results_df = pd.DataFrame(results)
    print(f"\n{'=' * 60}")
    print("ИТОГОВАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ДЛЯ IRIS DATASET")
    print(f"{'=' * 60}")
    print(results_df.round(4))

    # Визуализация лучшего результата
    print(f"\nВизуализация лучшего результата (запуск {best_run})...")
    visualize_clustering(train_points, best_clusters, best_centroids,
                         feature_names, f"Лучшая кластеризация Iris (запуск {best_run})")

    # График точности кластеризации
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(results_df['run'], results_df['train_ari'], 'bo-', label='Train ARI', linewidth=2)
    plt.plot(results_df['run'], results_df['test_ari'], 'ro-', label='Test ARI', linewidth=2)
    plt.xlabel('Номер запуска')
    plt.ylabel('Adjusted Rand Index')
    plt.title('Точность кластеризации Iris (ARI)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(results_df['run'], results_df['train_silhouette'], 'bo-',
             label='Train Silhouette', linewidth=2)
    plt.plot(results_df['run'], results_df['test_silhouette'], 'ro-',
             label='Test Silhouette', linewidth=2)
    plt.xlabel('Номер запуска')
    plt.ylabel('Silhouette Score')
    plt.title('Качество кластеризации Iris (Silhouette)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Статистика по запускам
    print(f"\n{'=' * 60}")
    print("СТАТИСТИКА ПО ВСЕМ ЗАПУСКАМ НА IRIS DATASET")
    print(f"{'=' * 60}")
    print(f"Средний ARI (обучающая): {results_df['train_ari'].mean():.4f} ± {results_df['train_ari'].std():.4f}")
    print(f"Средний ARI (тестовая): {results_df['test_ari'].mean():.4f} ± {results_df['test_ari'].std():.4f}")
    print(
        f"Средний Silhouette (обучающая): {results_df['train_silhouette'].mean():.4f} ± {results_df['train_silhouette'].std():.4f}")
    print(
        f"Средний Silhouette (тестовая): {results_df['test_silhouette'].mean():.4f} ± {results_df['test_silhouette'].std():.4f}")
    print(f"Среднее количество итераций: {results_df['iterations'].mean():.1f}")


if __name__ == '__main__':
    main()