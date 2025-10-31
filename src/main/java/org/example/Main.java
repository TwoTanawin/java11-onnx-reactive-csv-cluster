package org.example;

import ai.onnxruntime.*;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.*;
import java.util.stream.Collectors;

public class Main {

    private static final double EARTH_RADIUS_KM = 6371.0;

    // Haversine distance for single points
    public static double haversine(double lat1, double lon1, double lat2, double lon2) {
        double dLat = Math.toRadians(lat2 - lat1);
        double dLon = Math.toRadians(lon2 - lon1);
        lat1 = Math.toRadians(lat1);
        lat2 = Math.toRadians(lat2);

        double a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
                Math.cos(lat1) * Math.cos(lat2) *
                        Math.sin(dLon / 2) * Math.sin(dLon / 2);
        double c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
        return EARTH_RADIUS_KM * c;
    }

    // Distance score
    public static int distanceScore(double distance) {
        if (distance < 1) return 100;
        else if (distance < 10) return 80;
        else if (distance < 20) return 60;
        else if (distance < 50) return 40;
        else return 0;
    }

    // Predict cluster for one point using env/session pattern
    public static int predictOnnxCluster(OrtEnvironment env, OrtSession session, double lat, double lon) throws OrtException {
        float[] inputData = new float[]{(float) lat, (float) lon};
        long[] shape = new long[]{1, 2};

        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape);
             OrtSession.Result result = session.run(Collections.singletonMap(session.getInputNames().iterator().next(), tensor))) {

            long predicted = ((long[]) result.get(0).getValue())[0];
            return (int) predicted;
        }
    }

    private static List<Map<String, Object>> readCsv(String csvPath) throws IOException {
        try (BufferedReader reader = new BufferedReader(new FileReader(csvPath))) {
            return reader.lines()
                    .skip(1)
                    .map(line -> {
                        String[] parts = line.split(",");
                        Map<String, Object> row = new HashMap<>();
                        row.put("id", parts[0]);
                        row.put("latitude", Double.parseDouble(parts[1]));
                        row.put("longitude", Double.parseDouble(parts[2]));
                        return row;
                    })
                    .collect(Collectors.toList());
        }
    }

    private static void predictClusters(OrtEnvironment env, OrtSession session, List<Map<String, Object>> list) throws OrtException {
        float[] coordsFlat = new float[list.size() * 2];
        for (int i = 0; i < list.size(); i++) {
            Map<String, Object> row = list.get(i);
            coordsFlat[i * 2] = ((Double) row.get("latitude")).floatValue();
            coordsFlat[i * 2 + 1] = ((Double) row.get("longitude")).floatValue();
        }

        long[] shape = new long[]{list.size(), 2};
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(coordsFlat), shape);
             OrtSession.Result result = session.run(Collections.singletonMap(session.getInputNames().iterator().next(), tensor))) {

            long[] predictedClusters = (long[]) result.get(0).getValue();
            for (int i = 0; i < list.size(); i++) {
                list.get(i).put("cluster", (int) predictedClusters[i]);
            }
        }
    }

    private static Flux<Map<String, Object>> filterAndScore(List<Map<String, Object>> list, int clusterId, double refLat, double refLon) {
        return Flux.fromIterable(list)
                .filter(row -> row.get("cluster").equals(clusterId))
                .map(row -> {
                    double lat = (Double) row.get("latitude");
                    double lon = (Double) row.get("longitude");
                    double distance = haversine(lat, lon, refLat, refLon);
                    row.put("distance_km", distance);
                    row.put("score", distanceScore(distance));
                    return row;
                })
                .sort((a, b) -> Integer.compare((int) b.get("score"), (int) a.get("score")))
                .take(10);
    }

    public static Mono<Void> mainReactive(String csvPath, String onnxModelPath, double newLat, double newLon) {
        return Mono.fromCallable(() -> {
                    OrtEnvironment env = OrtEnvironment.getEnvironment();
                    OrtSession.SessionOptions options = new OrtSession.SessionOptions();
                    OrtSession session = env.createSession(onnxModelPath, options);
                    return Map.of("env", env, "session", session);
                })
                .flatMapMany(map -> {
                    OrtEnvironment env = (OrtEnvironment) map.get("env");
                    OrtSession session = (OrtSession) map.get("session");

                    try {
                        List<Map<String, Object>> list = readCsv(csvPath);
                        predictClusters(env, session, list);
                        int clusterId = predictOnnxCluster(env, session, newLat, newLon);
                        System.out.println("✅ Predicted cluster: " + clusterId);
                        return filterAndScore(list, clusterId, newLat, newLon);
                    } catch (IOException | OrtException e) {
                        return Flux.error(e);
                    }
                })
                .doOnNext(System.out::println)
                .then();
    }


    public static void main(String[] args) {
        long start = System.currentTimeMillis();
        mainReactive(
                "E:\\Hydroneo\\Analytics\\disease\\data\\cleaned_data_removed_ZERO.csv",
                "E:\\Hydroneo\\Analytics\\disease\\models\\kmean_2_model_20251029_111224.onnx",
                13.569897781688686,
                100.05840911221225
        ).block();
        long end = System.currentTimeMillis();
        System.out.println("Time taken: " + (end - start) / 1000.0 + " seconds");
    }
}
