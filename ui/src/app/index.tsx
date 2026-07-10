import React, { useState, useEffect, useRef } from 'react';
import { StyleSheet, View, Text, TouchableOpacity, Switch, Platform, Modal, TextInput } from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';

export default function App() {
  const [permission, requestPermission] = useCameraPermissions();
  const [isStreaming, setIsStreaming] = useState(false);
  const [sensitivity, setSensitivity] = useState('medium');
  const [result, setResult] = useState<any>(null);
  
  // Lấy IP mặc định từ biến môi trường, fallback về '192.168.1.100'
  const defaultIp = process.env.EXPO_PUBLIC_BACKEND_IP || '192.168.1.100';
  const [ipAddress, setIpAddress] = useState(defaultIp);
  
  const [showSettings, setShowSettings] = useState(false);
  
  const cameraRef = useRef<any>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const intervalRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    return () => stopStreaming();
  }, []);



  // Thêm ref để track trạng thái capture thay vì dùng setInterval
  const isCapturingRef = useRef(false);

  const startStreaming = () => {
    if (isStreaming) return;
    
    // Connect WebSocket
    const wsUrl = `ws://${ipAddress}:8000/ws/stream?camera_id=cam_01&sensitivity=${sensitivity}`;
    const ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
      console.log('WebSocket connected');
      setIsStreaming(true);
      isCapturingRef.current = true;
      
      // Hàm đệ quy để chụp ảnh, đợi ảnh trước chụp xong mới chụp ảnh sau
      const captureFrame = async () => {
        if (!isCapturingRef.current || ws.readyState !== WebSocket.OPEN) return;
        
        try {
          if (cameraRef.current) {
            const pic = await cameraRef.current.takePictureAsync({
              quality: 0.1,
              base64: true,
              skipProcessing: true,
              shutterSound: false // Tắt tiếng và hiệu ứng chớp (nếu OS hỗ trợ)
            });
            if (pic && pic.base64 && isCapturingRef.current) {
              ws.send(pic.base64);
            }
          }
        } catch (e) {
          console.log("Error capturing frame", e);
        }
        
        // Gọi lại chính nó sau 100ms
        if (isCapturingRef.current) {
          setTimeout(captureFrame, 100);
        }
      };
      
      captureFrame();
    };

    ws.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);
        console.log("Received AI Result:", data);
        setResult(data);
      } catch (err) {
        console.log("Error parsing result", err);
      }
    };

    ws.onerror = (e) => {
      console.log('WebSocket error', e);
      stopStreaming();
    };

    ws.onclose = () => {
      console.log('WebSocket closed');
      stopStreaming();
    };

    wsRef.current = ws;
  };

  const stopStreaming = () => {
    setIsStreaming(false);
    isCapturingRef.current = false;
    
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setResult(null);
  };

  const toggleSensitivity = () => {
    const levels = ['low', 'medium', 'high'];
    const next = levels[(levels.indexOf(sensitivity) + 1) % levels.length];
    setSensitivity(next);
  };

  if (!permission) return <View />;
  if (!permission.granted) {
    return (
      <View style={styles.container}>
        <Text style={{ textAlign: 'center', color: 'white' }}>We need your permission to show the camera</Text>
        <TouchableOpacity onPress={requestPermission} style={styles.button}>
          <Text style={styles.buttonText}>Grant Permission</Text>
        </TouchableOpacity>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {/* Top Bar cho Settings */}
      <View style={styles.topBar}>
        <TouchableOpacity style={styles.badge} onPress={() => setShowSettings(true)}>
          <Text style={styles.badgeText}>⚙️ Settings</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.badge} onPress={toggleSensitivity}>
          <Text style={styles.badgeText}>Sensitivity: {sensitivity.toUpperCase()}</Text>
        </TouchableOpacity>
        <View style={styles.badge}>
          <Text style={styles.badgeText}>{isStreaming ? 'STREAMING' : 'READY'}</Text>
        </View>
      </View>

      {/* Settings Modal */}
      <Modal visible={showSettings} animationType="slide" transparent={true}>
        <View style={styles.modalContainer}>
          <View style={styles.modalContent}>
            <Text style={styles.modalTitle}>App Settings</Text>
            
            <Text style={styles.label}>Backend IP Address:</Text>
            <TextInput
              style={styles.input}
              value={ipAddress}
              onChangeText={setIpAddress}
              keyboardType="numeric"
            />

            <Text style={styles.label}>Sensitivity:</Text>
            <View style={styles.sensitivityRow}>
              {['low', 'medium', 'high'].map(s => (
                <TouchableOpacity 
                  key={s} 
                  style={[styles.senBtn, sensitivity === s && styles.senBtnActive]}
                  onPress={() => setSensitivity(s)}
                >
                  <Text style={styles.senBtnText}>{s}</Text>
                </TouchableOpacity>
              ))}
            </View>

            <TouchableOpacity style={styles.closeButton} onPress={() => setShowSettings(false)}>
              <Text style={styles.buttonText}>Close</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>

      {/* Màn hình Camera nằm ở giữa */}
      <View style={styles.cameraContainer}>
        <CameraView 
          style={styles.camera} 
          facing="back"
          ref={cameraRef}
        />
        
        {/* Draw Bounding Box if fall is detected and bbox exists */}
        {result && result.bounding_box && (
          <View style={[
            styles.boundingBox, 
            { 
              borderColor: result.fall_detected ? 'red' : 'green',
              // Tạm thời fix tọa độ
              left: '20%', 
              top: '20%',
              width: '60%',
              height: '60%'
            }
          ]}>
            <Text style={[styles.boxLabel, { backgroundColor: result.fall_detected ? 'red' : 'green' }]}>
              {result.person_id}
            </Text>
          </View>
        )}
      </View>

      {/* Bottom Controls */}
      <View style={styles.bottomBar}>
        {/* Result Alert */}
        {result && result.fall_detected && (
          <View style={styles.alertBox}>
            <Text style={styles.alertText}>🚨 FALL DETECTED! 🚨</Text>
            <Text style={styles.alertSubText}>Probability: {result.fall_probability}</Text>
          </View>
        )}

        <TouchableOpacity 
          style={[styles.streamButton, isStreaming && styles.streamButtonActive]} 
          onPress={isStreaming ? stopStreaming : startStreaming}
        >
          <Text style={styles.buttonText}>{isStreaming ? 'Stop Stream' : 'Start Stream'}</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: 'black',
    flexDirection: 'column',
    justifyContent: 'space-between',
    paddingTop: 40,
    paddingBottom: 20,
    paddingHorizontal: 20,
  },
  cameraContainer: {
    flex: 1,
    marginVertical: 10,
    borderRadius: 15,
    overflow: 'hidden',
    backgroundColor: '#333',
  },
  camera: {
    flex: 1,
    width: '100%',
    height: '100%',
  },
  topBar: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    padding: 40,
    paddingTop: 60,
  },
  badge: {
    backgroundColor: 'rgba(0,0,0,0.5)',
    padding: 8,
    borderRadius: 8,
  },
  badgeText: {
    color: '#fff',
    fontWeight: 'bold',
  },
  bottomBar: {
    position: 'absolute',
    bottom: 50,
    width: '100%',
    alignItems: 'center',
  },
  streamButton: {
    backgroundColor: '#2196F3',
    paddingVertical: 15,
    paddingHorizontal: 30,
    borderRadius: 30,
  },
  streamButtonActive: {
    backgroundColor: '#F44336',
  },
  buttonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: 'bold',
  },
  alertBox: {
    position: 'absolute',
    top: '40%',
    alignSelf: 'center',
    backgroundColor: 'rgba(255, 0, 0, 0.8)',
    padding: 20,
    borderRadius: 10,
    alignItems: 'center',
  },
  alertText: {
    color: 'white',
    fontSize: 24,
    fontWeight: 'bold',
  },
  alertSubText: {
    color: 'white',
    fontSize: 16,
    marginTop: 5,
  },
  boundingBox: {
    position: 'absolute',
    borderWidth: 3,
    backgroundColor: 'transparent',
  },
  boxLabel: {
    position: 'absolute',
    top: -20,
    left: -3,
    color: 'white',
    paddingHorizontal: 4,
    fontWeight: 'bold',
    overflow: 'hidden',
  },
  modalContainer: {
    flex: 1,
    justifyContent: 'center',
    backgroundColor: 'rgba(0,0,0,0.7)',
    padding: 20,
  },
  modalContent: {
    backgroundColor: 'white',
    padding: 20,
    borderRadius: 15,
  },
  modalTitle: {
    fontSize: 20,
    fontWeight: 'bold',
    marginBottom: 20,
    textAlign: 'center',
  },
  label: {
    fontSize: 16,
    fontWeight: 'bold',
    marginTop: 10,
    marginBottom: 5,
  },
  input: {
    borderWidth: 1,
    borderColor: '#ccc',
    padding: 10,
    borderRadius: 8,
    fontSize: 16,
  },
  sensitivityRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 10,
  },
  senBtn: {
    padding: 10,
    borderWidth: 1,
    borderColor: '#ccc',
    borderRadius: 8,
    flex: 1,
    marginHorizontal: 5,
    alignItems: 'center',
  },
  senBtnActive: {
    backgroundColor: '#2196F3',
    borderColor: '#2196F3',
  },
  senBtnText: {
    fontWeight: 'bold',
  },
  closeButton: {
    backgroundColor: '#333',
    padding: 15,
    borderRadius: 8,
    alignItems: 'center',
    marginTop: 30,
  }
});
